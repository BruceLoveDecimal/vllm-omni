# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for speculative AR-Diffusion chunks (SpecWM)."""

from __future__ import annotations

import dataclasses
import math
from collections import OrderedDict
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.experimental.ar_diffusion.capability import (
    ARDiffusionCrossAttentionKVSpec,
    ARDiffusionKVBranchSpec,
    ARDiffusionKVCacheSpec,
)
from vllm_omni.experimental.ar_diffusion.kv_cache import ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.runner import ARDiffusionModelRunner
from vllm_omni.experimental.ar_diffusion.spec_decode import (
    ARDiffusionSpeculativeConfig,
    ARDiffusionSpeculatorConfig,
    BaseARDiffusionSpeculator,
    ChunkRoute,
    SpeculativeChunkOps,
    SpeculativeChunkRouter,
    build_ar_diffusion_speculator,
    register_ar_diffusion_speculative_method,
    relative_l1_error,
    resolve_ar_diffusion_speculative_config,
    speculate_chunk,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

BLOCK = 16


def make_config(**overrides) -> ARDiffusionSpeculativeConfig:
    values = {"method": "test_draft", "tau_accept": 0.2, "tau_reject": 0.3}
    values.update(overrides)
    return ARDiffusionSpeculativeConfig(**values)


# ── config ────────────────────────────────────────────────────────────────


def test_config_requires_method_and_thresholds():
    with pytest.raises(ValueError, match="tau_reject"):
        ARDiffusionSpeculativeConfig.from_dict({"method": "lingbot_world_draft", "tau_accept": 0.1})


def test_config_rejects_unknown_fields_and_inverted_thresholds():
    with pytest.raises(ValueError, match="Unknown"):
        ARDiffusionSpeculativeConfig.from_dict({"method": "x", "tau_accept": 0, "tau_reject": 1, "tau": 2})
    with pytest.raises(ValueError, match="must not exceed"):
        make_config(tau_accept=0.5, tau_reject=0.4)
    with pytest.raises(ValueError, match="refine_schedule"):
        make_config(refine_schedule=(3, 0))


def test_builtin_lingbot_method_requires_a_draft_checkpoint():
    raw = {"method": "lingbot_world_draft", "tau_accept": 0.24, "tau_reject": 0.27}
    with pytest.raises(ValueError, match="draft checkpoint"):
        ARDiffusionSpeculativeConfig.from_dict(raw)
    config = ARDiffusionSpeculativeConfig.from_dict({**raw, "model": "robbyant/lingbot-world-v2-1.3b-causal-fast"})
    assert config.speculator_config.speculator_class.endswith("lingbot_world.spec_decode.LingBotWorldSpeculator")


def test_unknown_method_is_an_error():
    with pytest.raises(ValueError, match="Unknown AR-Diffusion speculative method"):
        make_config(method="missing").speculator_config


def test_config_is_read_from_model_config_and_absent_by_default():
    assert resolve_ar_diffusion_speculative_config(SimpleNamespace(model_config={})) is None
    assert resolve_ar_diffusion_speculative_config(SimpleNamespace()) is None
    od_config = SimpleNamespace(
        model_config={
            "ar_diffusion_speculative_config": {
                "method": "lingbot_world_draft",
                "model": "draft",
                "tau_accept": 0.2,
                "tau_reject": 0.3,
                "refine_schedule": [3, 1],
            }
        }
    )
    config = resolve_ar_diffusion_speculative_config(od_config)
    assert config is not None
    assert config.refine_schedule == (3, 1)
    assert config.burst_reject_count == 2
    assert config.burst_fallback_chunks == 4


# ── router ────────────────────────────────────────────────────────────────


def test_relative_l1_error():
    target = torch.tensor([1.0, -1.0, 2.0])
    assert relative_l1_error(target, target) == 0.0
    assert relative_l1_error(torch.zeros(3), target) == pytest.approx(1.0, rel=1e-5)
    with pytest.raises(ValueError, match="shape"):
        relative_l1_error(torch.zeros(2), target)


def test_router_thresholds_are_half_open():
    router = SpeculativeChunkRouter(make_config(burst_reject_count=0))
    plan = router.plan(transition=True)
    assert router.decide(plan, 0.1999).route is ChunkRoute.ACCEPT
    assert router.decide(router.plan(transition=False), 0.2).route is ChunkRoute.REFINE
    assert router.decide(router.plan(transition=False), 0.2999).route is ChunkRoute.REFINE
    assert router.decide(router.plan(transition=False), 0.3).route is ChunkRoute.REJECT


def test_refine_schedule_follows_transitions_and_chunk_position():
    router = SpeculativeChunkRouter(make_config())
    steps = []
    for transition in (False, False, False, False, True, False, False):
        steps.append(router.plan(transition=transition).refine_steps)
    # The first chunk is a transition even when the caller does not say so.
    assert steps == [3, 2, 1, 1, 3, 2, 1]


def test_reject_burst_switches_to_target_only_chunks():
    router = SpeculativeChunkRouter(make_config(burst_reject_count=2, burst_fallback_chunks=3))
    routes = []
    scores = [0.5, 0.5, None, None, None, 0.5, 0.1, 0.5]
    for score in scores:
        plan = router.plan(transition=False)
        if plan.speculate:
            routes.append(router.decide(plan, score).route)
        else:
            routes.append(router.decide(plan, None).route)
    assert routes == [
        ChunkRoute.REJECT,
        ChunkRoute.REJECT,
        ChunkRoute.FALLBACK,
        ChunkRoute.FALLBACK,
        ChunkRoute.FALLBACK,
        ChunkRoute.REJECT,
        ChunkRoute.ACCEPT,
        ChunkRoute.REJECT,
    ]
    assert router.counts[ChunkRoute.FALLBACK] == 3


class RecordingOps:
    def __init__(self, draft: torch.Tensor, probe: torch.Tensor) -> None:
        self.draft = draft
        self.probe_value = probe
        self.calls: list[str] = []

    def ops(self) -> SpeculativeChunkOps:
        return SpeculativeChunkOps(
            propose=self._propose, probe=self._probe, refine=self._refine, generate=self._generate
        )

    def _propose(self):
        self.calls.append("propose")
        return self.draft

    def _probe(self):
        self.calls.append("probe")
        return self.probe_value

    def _refine(self, steps):
        self.calls.append(f"refine{steps}")
        return torch.full_like(self.draft, float(steps))

    def _generate(self):
        self.calls.append("generate")
        return torch.full_like(self.draft, -1.0)


@pytest.mark.parametrize(
    ("draft_value", "transitions", "expected_calls", "expected_route"),
    [
        (1.0, (True,), ["propose", "probe"], ChunkRoute.ACCEPT),
        (1.25, (True,), ["propose", "probe", "refine3"], ChunkRoute.REFINE),
        (1.25, (True, False, False), ["propose", "probe"], ChunkRoute.REFINE),
        (2.0, (True,), ["propose", "probe", "generate"], ChunkRoute.REJECT),
    ],
)
def test_speculate_chunk_calls(draft_value, transitions, expected_calls, expected_route):
    router = SpeculativeChunkRouter(make_config())
    for transition in transitions[:-1]:
        router.plan(transition=transition)
    recorder = RecordingOps(torch.full((4,), draft_value), torch.ones(4))
    latent, decision = speculate_chunk(router, recorder.ops(), transition=transitions[-1])
    assert recorder.calls == expected_calls
    assert decision.route is expected_route
    if expected_calls == ["propose", "probe"] and expected_route is ChunkRoute.REFINE:
        # One refine stage is the probe itself: no further target call.
        assert torch.equal(latent, recorder.probe_value)


def test_threshold_anchors_select_target_or_draft_only():
    reject_all = SpeculativeChunkRouter(make_config(tau_accept=0.0, tau_reject=0.0, burst_reject_count=0))
    recorder = RecordingOps(torch.ones(4), torch.ones(4))
    latent, decision = speculate_chunk(reject_all, recorder.ops(), transition=True)
    assert decision.route is ChunkRoute.REJECT
    assert torch.equal(latent, torch.full((4,), -1.0))

    accept_all = SpeculativeChunkRouter(make_config(tau_accept=math.inf, tau_reject=math.inf))
    recorder = RecordingOps(torch.full((4,), 9.0), torch.ones(4))
    latent, decision = speculate_chunk(accept_all, recorder.ops(), transition=True)
    assert decision.route is ChunkRoute.ACCEPT
    assert torch.equal(latent, recorder.draft)


# ── runner hooks ──────────────────────────────────────────────────────────


def target_spec(capacity: int = 2) -> ARDiffusionKVCacheSpec:
    return ARDiffusionKVCacheSpec(
        num_layers=2,
        num_kv_heads=4,
        head_size=64,
        tokens_per_frame=BLOCK,
        frames_per_block=3,
        window_frames=5,
        sink_frames=1,
        kv_branches=(ARDiffusionKVBranchSpec("main", 0),),
        session_capacity=capacity,
        cross_attention=(ARDiffusionCrossAttentionKVSpec("text", 8),),
    )


class FakeSpeculator(BaseARDiffusionSpeculator):
    loaded: list[object] = []

    def load_model(self, pipeline):
        self.loaded.append(pipeline)

    def draft_kv_cache_spec(self, target_spec):
        return ARDiffusionKVCacheSpec(
            num_layers=1,
            num_kv_heads=2,
            head_size=64,
            tokens_per_frame=target_spec.tokens_per_frame,
            frames_per_block=target_spec.frames_per_block,
            window_frames=target_spec.window_frames,
            sink_frames=target_spec.sink_frames,
            kv_branches=target_spec.kv_branches,
            session_capacity=target_spec.session_capacity,
            cross_attention=target_spec.cross_attention,
        )


class FakeSpeculatorConfig(ARDiffusionSpeculatorConfig):
    speculator_class = f"{__name__}.FakeSpeculator"
    requires_draft_model = False


class GreedyDraft(FakeSpeculator):
    """A draft whose sessions pin so much model-owned state that only one fits."""

    def draft_kv_cache_spec(self, target_spec):
        return dataclasses.replace(
            super().draft_kv_cache_spec(target_spec),
            model_owned_state_bytes_per_session=3 << 26,
        )


class GreedyDraftConfig(FakeSpeculatorConfig):
    speculator_class = f"{__name__}.GreedyDraft"


register_ar_diffusion_speculative_method("test_draft", FakeSpeculatorConfig)
register_ar_diffusion_speculative_method("test_greedy_draft", GreedyDraftConfig)


class CapablePipeline:
    def __init__(self, spec: ARDiffusionKVCacheSpec) -> None:
        self.spec = spec
        self.closes: list[str] = []
        self.resets: list[str] = []

    def ar_diffusion_kv_cache_spec(self):
        return self.spec

    @contextmanager
    def bind_ar_diffusion_state(self, session_id, state):
        yield

    def reset_ar_diffusion_session(self, session_id):
        self.resets.append(session_id)

    def close_ar_diffusion_session(self, session_id):
        self.closes.append(session_id)


@pytest.fixture(autouse=True)
def platform_synchronize(monkeypatch):
    monkeypatch.setattr(
        "vllm_omni.experimental.ar_diffusion.runner.current_omni_platform",
        SimpleNamespace(synchronize=lambda: None),
    )


def make_runner(pipeline, *, available_bytes: int = 1 << 28, method: str = "test_draft") -> ARDiffusionModelRunner:
    runner = object.__new__(ARDiffusionModelRunner)
    runner.od_config = SimpleNamespace(
        max_num_seqs=1,
        dtype=torch.float32,
        enforce_eager=True,
        step_execution=False,
        model_config={"ar_diffusion_speculative_config": {"method": method, "tau_accept": 0.2, "tau_reject": 0.3}},
    )
    runner.device = torch.device("cpu")
    runner.pipeline = pipeline
    runner.ar_diffusion_kv_config = ARDiffusionKVConfig(enable=True, gpu_memory_fraction=0.1)
    runner.kv_cache = None
    runner.noisy_kv_cache = None
    runner._ar_diffusion_capability = None
    runner._ar_diffusion_noisy_kv_capability = None
    runner._ar_diffusion_kv_cache_spec = None
    runner._sessions = OrderedDict()
    runner._session_capacity = 0
    runner._perf_e2e_times = []
    runner._stepwise_chunk_started = {}
    runner._active_stepwise_request_id = None
    runner.state_cache = {}
    runner.input_batch = None
    runner.speculator = build_ar_diffusion_speculator(runner.od_config, runner.device)
    runner._preallocate_kv_cache(available_bytes=available_bytes)
    return runner


def request(session_id: str, **extra) -> SimpleNamespace:
    return SimpleNamespace(
        request_id=f"req-{session_id}",
        sampling_params=SimpleNamespace(extra_args={"session_id": session_id, **extra}),
    )


def test_runner_without_speculative_config_has_no_speculator():
    assert build_ar_diffusion_speculator(SimpleNamespace(model_config={}), None) is None
    assert ARDiffusionModelRunner.speculator is None


def test_runner_allocates_a_draft_pool_with_the_draft_geometry():
    runner = make_runner(CapablePipeline(target_spec()))
    speculator = runner.speculator
    assert isinstance(speculator, FakeSpeculator)
    draft_cache = speculator.draft_kv_cache
    assert draft_cache is not None
    assert draft_cache.num_layers == 1
    assert draft_cache.num_kv_heads == 2
    assert draft_cache.block_size == runner.kv_cache.block_size
    assert runner._session_capacity == min(runner.kv_cache.session_capacity, draft_cache.session_capacity)


def test_draft_pool_is_sized_to_the_admitted_sessions_not_to_free_memory():
    runner = make_runner(CapablePipeline(target_spec()), available_bytes=1 << 30)
    draft_cache = runner.speculator.draft_kv_cache
    assert draft_cache.session_capacity == runner.kv_cache.session_capacity
    # Pages for two sessions plus shared scratch, not a gigabyte of pages.
    assert draft_cache.memory_budget_bytes < (1 << 30) // 10


def test_session_capacity_is_limited_by_the_draft_pool():
    runner = make_runner(CapablePipeline(target_spec()), method="test_greedy_draft")
    assert runner.kv_cache.session_capacity == 2
    assert runner._session_capacity == 1


def test_execute_binds_draft_session_and_close_releases_both_pools(monkeypatch):
    pipeline = CapablePipeline(target_spec())
    runner = make_runner(pipeline)
    speculator = runner.speculator
    draft_cache = speculator.draft_kv_cache
    free_draft = draft_cache.manager.block_pool.get_num_free_blocks()
    seen = []

    def forward(self, req, kv_prefetch_job=None, diffusion_kv_metadata=None):
        state = speculator.draft_state
        seen.append(speculator.bound_session_id)
        ctx = state.get_kv_caches("main", seq_len=BLOCK * 3, commit_current=True)[0].forward_ctx
        ctx.ensure_video_slots(torch.device("cpu"))
        state.commit_paged_context("main")
        return SimpleNamespace(error=None)

    monkeypatch.setattr(DiffusionModelRunner, "execute_model", forward)
    runner.execute_model(request("world"))
    assert seen == ["world"]
    assert draft_cache.manager.block_pool.get_num_free_blocks() < free_draft
    with pytest.raises(RuntimeError, match="without a bound session"):
        speculator.bound_session_id

    runner.close_session("world")
    assert draft_cache.manager.block_pool.get_num_free_blocks() == free_draft
    assert "world" not in speculator._draft_states


def test_forward_exception_releases_the_draft_session(monkeypatch):
    runner = make_runner(CapablePipeline(target_spec()))
    speculator = runner.speculator
    draft_cache = speculator.draft_kv_cache
    free_draft = draft_cache.manager.block_pool.get_num_free_blocks()

    def boom(self, req, kv_prefetch_job=None, diffusion_kv_metadata=None):
        speculator.router("broken").plan(transition=True)
        ctx = speculator.draft_state.get_kv_caches("main", seq_len=BLOCK, commit_current=True)[0].forward_ctx
        ctx.ensure_video_slots(torch.device("cpu"))
        raise RuntimeError("draft exploded")

    monkeypatch.setattr(DiffusionModelRunner, "execute_model", boom)
    with pytest.raises(RuntimeError, match="draft exploded"):
        runner.execute_model(request("broken"))
    assert "broken" not in speculator._draft_states
    assert "broken" not in speculator._routers
    assert draft_cache.manager.block_pool.get_num_free_blocks() == free_draft


def test_lru_eviction_releases_draft_state(monkeypatch):
    runner = make_runner(CapablePipeline(target_spec(capacity=2)))
    speculator = runner.speculator
    monkeypatch.setattr(
        DiffusionModelRunner,
        "execute_model",
        lambda self, req, kv_prefetch_job=None, diffusion_kv_metadata=None: SimpleNamespace(error=None),
    )
    for session_id in ("a", "b", "c"):
        runner.execute_model(request(session_id))
    assert tuple(runner._sessions) == ("b", "c")
    assert set(speculator._draft_states) == {"b", "c"}
