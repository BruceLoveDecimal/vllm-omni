# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU contracts for LingBot World speculative blocks.

Fake transformers return a deterministic flow so the speculative block can be
compared bit-for-bit with the native sampler: rejecting every block must
reproduce target-only output, and accepting every block must reproduce
draft-only output, with the same request generator.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

import vllm_omni.diffusion.models.lingbot_world.dmd_block as lingbot_dmd_block
from vllm_omni.diffusion.models.lingbot_world.dmd_block import ARBlockContext, LingBotDMDBlockRunner
from vllm_omni.diffusion.models.lingbot_world.pipeline import _build_shifted_flow_schedule
from vllm_omni.diffusion.models.lingbot_world.spec_decode import (
    LingBotWorldSpeculator,
    SpeculativeLingBotDMDBlockRunner,
    draft_transformer_kwargs,
)
from vllm_omni.experimental.ar_diffusion.spec_decode import ARDiffusionSpeculativeConfig, ChunkRoute

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SHAPE = (1, 2, 3, 2, 2)


class FakeTransformer(torch.nn.Module):
    """Flow linear in the noisy latent, distinct per model."""

    def __init__(self, scale: float) -> None:
        super().__init__()
        self.scale = scale
        self.config = SimpleNamespace(patch_size=(1, 1, 1), out_channels=2)
        self.calls: list[tuple[float, bool]] = []

    def forward(self, *, hidden_states, timestep, cache, update_cache, **kwargs):
        del cache, kwargs
        self.calls.append((float(timestep), bool(update_cache)))
        latents = hidden_states[:, :2].float()
        return self.scale * latents + 1e-3 * timestep.float() + 0.1 * hidden_states[:, 2:4].float()


class FakeState:
    def __init__(self) -> None:
        self.commits = 0

    def get_kv_caches(self, branch, *, seq_len, commit_current):
        del branch, seq_len, commit_current
        return []

    def commit_paged_context(self, branch):
        del branch
        self.commits += 1


class Progress:
    def update(self):
        pass


@pytest.fixture(autouse=True)
def no_forward_context(monkeypatch):
    monkeypatch.setattr(lingbot_dmd_block, "set_forward_context_denoise_step_idx", lambda index: None)


def make_speculator(**overrides) -> LingBotWorldSpeculator:
    values = {
        "method": "lingbot_world_draft",
        "model": "draft",
        "tau_accept": 0.2,
        "tau_reject": 0.3,
        "burst_reject_count": 0,
    }
    values.update(overrides)
    return LingBotWorldSpeculator(SimpleNamespace(), ARDiffusionSpeculativeConfig(**values), torch.device("cpu"))


def block_inputs():
    generator = torch.Generator().manual_seed(1234)
    condition = torch.randn(1, 4, *SHAPE[2:], generator=generator)
    camera = torch.randn(1, 6, *SHAPE[2:], generator=generator)
    return {
        "condition": condition,
        "camera": camera,
        "prompt_embeds": torch.zeros(1, 2, 4),
        "cache": None,
        "start_frame": 0,
        "schedule": _build_shifted_flow_schedule(flow_shift=5.0),
        "progress_bar": Progress(),
    }


def native_block(transformer, state=None):
    runner = LingBotDMDBlockRunner(transformer, device=torch.device("cpu"), enforce_eager=True)
    if state is None:
        state = FakeState()
    ar = ARBlockContext(state=state, cross_attention=[], branch="main")
    return runner.generate_block(ar=ar, generator=torch.Generator().manual_seed(7), **block_inputs())


def speculative_block(speculator, target, draft, *, session_id="world", runner=None, start_frame=0):
    if runner is None:
        runner = SpeculativeLingBotDMDBlockRunner(
            target, draft, device=torch.device("cpu"), enforce_eager=True, speculator=speculator
        )
    draft_state = FakeState()
    runner._draft_context = lambda prompt_embeds: ARBlockContext(state=draft_state, cross_attention=[], branch="main")
    target_state = FakeState()
    ar = ARBlockContext(state=target_state, cross_attention=[], branch="main")
    inputs = block_inputs()
    inputs["start_frame"] = start_frame
    with speculator.bind_session(session_id):
        latents = runner.generate_block(ar=ar, generator=torch.Generator().manual_seed(7), **inputs)
    return latents, runner, target_state, draft_state


def test_reject_every_block_reproduces_target_only_output():
    speculator = make_speculator(tau_accept=0.0, tau_reject=0.0)
    target, draft = FakeTransformer(0.5), FakeTransformer(0.3)
    latents, runner, target_state, draft_state = speculative_block(speculator, target, draft)

    assert runner.last_decision.route is ChunkRoute.REJECT
    assert torch.equal(latents, native_block(FakeTransformer(0.5)))
    # Draft: four probes and its commit. Target: probe, four native steps, commit.
    assert [update for _, update in draft.calls] == [False] * 4 + [True]
    assert [update for _, update in target.calls] == [False] * 5 + [True]
    assert target_state.commits == 1
    assert draft_state.commits == 1


def test_accept_every_block_reproduces_draft_only_output():
    speculator = make_speculator(tau_accept=math.inf, tau_reject=math.inf)
    target, draft = FakeTransformer(0.5), FakeTransformer(0.3)
    latents, runner, _, _ = speculative_block(speculator, target, draft)

    assert runner.last_decision.route is ChunkRoute.ACCEPT
    assert torch.equal(latents, native_block(FakeTransformer(0.3)))
    # The accepted block costs the target one probe and one commit.
    assert [update for _, update in target.calls] == [False, True]


def test_refine_runs_the_scheduled_number_of_target_stages():
    speculator = make_speculator(tau_accept=0.0, tau_reject=math.inf, refine_schedule=(3, 2, 1))
    target, draft = FakeTransformer(0.5), FakeTransformer(0.3)
    runner = None
    probes_per_block = []
    for chunk in range(3):
        before = len(target.calls)
        _, runner, _, _ = speculative_block(speculator, target, draft, runner=runner, start_frame=3 * chunk)
        assert runner.last_decision.route is ChunkRoute.REFINE
        probes_per_block.append(sum(1 for _, update in target.calls[before:] if not update))
    # Probe plus 3, 2, then 0 extra stages (one stage is the probe itself).
    assert probes_per_block == [4, 3, 1]


def test_unbound_blocks_run_the_native_sampler():
    speculator = make_speculator()
    target, draft = FakeTransformer(0.5), FakeTransformer(0.3)
    runner = SpeculativeLingBotDMDBlockRunner(
        target, draft, device=torch.device("cpu"), enforce_eager=True, speculator=speculator
    )
    latents = runner.generate_block(ar=None, generator=torch.Generator().manual_seed(7), **block_inputs())
    reference = LingBotDMDBlockRunner(FakeTransformer(0.5), device=torch.device("cpu"), enforce_eager=True)
    expected = reference.generate_block(ar=None, generator=torch.Generator().manual_seed(7), **block_inputs())
    assert torch.equal(latents, expected)
    assert not draft.calls


def test_control_transition_follows_camera_changes():
    speculator = make_speculator(transition_tolerance=0.1)
    camera = torch.ones(1, 6, 3, 2, 2)
    with speculator.bind_session("world"):
        assert speculator.is_control_transition(camera, start_frame=0)
        assert not speculator.is_control_transition(camera * 1.05, start_frame=3)
        assert speculator.is_control_transition(-camera, start_frame=6)
    speculator.release_session("world")
    with speculator.bind_session("world"):
        # A released session starts over with a transition.
        assert speculator.is_control_transition(-camera, start_frame=9)


def test_refine_schedule_cannot_exceed_the_dmd_steps():
    with pytest.raises(ValueError, match="must not exceed"):
        make_speculator(refine_schedule=(5, 1))


def test_draft_architecture_comes_from_checkpoint_shapes():
    target = SimpleNamespace(
        config=SimpleNamespace(
            patch_size=(1, 2, 2),
            num_attention_heads=40,
            attention_head_dim=128,
            in_channels=36,
            out_channels=16,
            text_dim=4096,
            ffn_dim=13824,
            num_layers=40,
            sink_size=9,
            num_frames_per_block=3,
            sliding_window_num_frames=18,
        )
    )
    shapes = {
        "blocks.0.self_attn.q.weight": (1536, 1536),
        "blocks.0.ffn.0.weight": (8960, 1536),
        "text_embedding.0.weight": (1536, 4096),
        "patch_embedding.weight": (1536, 36, 1, 2, 2),
    }
    for index in range(30):
        shapes[f"blocks.{index}.norm3.weight"] = (1536,)
    kwargs = draft_transformer_kwargs(shapes, target)
    assert kwargs["num_layers"] == 30
    assert kwargs["num_attention_heads"] == 12
    assert kwargs["ffn_dim"] == 8960
    # Chunk geometry and attention window follow the target.
    assert kwargs["num_frames_per_block"] == 3
    assert kwargs["sink_size"] == 9

    shapes["text_embedding.0.weight"] = (1536, 2048)
    with pytest.raises(ValueError, match="text width"):
        draft_transformer_kwargs(shapes, target)
