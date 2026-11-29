# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Speculator base class and the runner-facing hooks.

The lifecycle follows vLLM's V2 speculators: the runner builds the speculator
from the deployment config, lets it load its draft model and bind itself to
the loaded pipeline, and allocates the draft KV pool next to its own. Session
binding, completion and release reach the draft pool through the same runner
paths that serve the target pool, so reset, close, LRU eviction and fail-closed
cleanup release both.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger
from vllm.utils.import_utils import resolve_obj_by_qualname

from vllm_omni.experimental.ar_diffusion.kv_cache.manager import ARDiffusionKVCache
from vllm_omni.experimental.ar_diffusion.kv_cache.state import ARDiffusionKVState
from vllm_omni.experimental.ar_diffusion.spec_decode.config import (
    ARDiffusionSpeculativeConfig,
    resolve_ar_diffusion_speculative_config,
)
from vllm_omni.experimental.ar_diffusion.spec_decode.router import (
    ChunkDecision,
    ChunkRoute,
    SpeculativeChunkOps,
    SpeculativeChunkRouter,
    speculate_chunk,
)

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVCacheSpec

logger = init_logger(__name__)

#: Chunks between aggregate route summaries in the log.
_LOG_INTERVAL_CHUNKS = 32
#: Smallest valid pool fraction; a pool raises it to admit one session.
_PROBE_MEMORY_FRACTION = 1e-9


class BaseARDiffusionSpeculator(ABC):
    """Draft-and-verify chunk generation behind an AR-Diffusion pipeline.

    Subclasses load the draft, attach themselves to the pipeline's chunk loop
    and describe the draft's KV geometry. Routing, the refine schedule, reject
    bursts and the per-session lifecycle live here.
    """

    def __init__(
        self,
        od_config: OmniDiffusionConfig,
        config: ARDiffusionSpeculativeConfig,
        device: torch.device | None,
    ) -> None:
        self.od_config = od_config
        self.config = config
        self.device = device
        self.draft_kv_cache: ARDiffusionKVCache | None = None
        self._draft_kv_spec: ARDiffusionKVCacheSpec | None = None
        self._draft_states: dict[str, ARDiffusionKVState] = {}
        self._routers: dict[str, SpeculativeChunkRouter] = {}
        self._bound_session_id: str | None = None
        self.total_counts: dict[ChunkRoute, int] = dict.fromkeys(ChunkRoute, 0)

    # ── model binding (subclass) ──────────────────────────────────────────

    @abstractmethod
    def load_model(self, pipeline: object) -> None:
        """Load the draft and attach to ``pipeline``'s chunk loop."""

    def draft_kv_cache_spec(self, target_spec: ARDiffusionKVCacheSpec) -> ARDiffusionKVCacheSpec | None:
        """Draft KV geometry, or ``None`` when the draft shares the target's cache."""
        del target_spec
        return None

    def reset_model_session(self, session_id: str) -> None:
        """Drop model-specific per-session state; called on every release."""
        del session_id

    # ── runner hooks ──────────────────────────────────────────────────────

    def allocate_kv_cache(
        self,
        target_cache: ARDiffusionKVCache,
        target_spec: ARDiffusionKVCacheSpec,
        *,
        session_capacity: int,
        available_bytes: int,
        allocate_tensors: bool,
    ) -> int:
        """Allocate the draft pool and return the sessions both pools can hold."""
        spec = self.draft_kv_cache_spec(target_spec)
        if spec is None:
            return session_capacity
        if spec.segmented is not None:
            raise ValueError("Speculative AR-Diffusion does not support segmented KV.")
        # The pool turns its whole budget into pages, so the draft budget is
        # sized to the sessions the target admitted rather than to the free
        # memory left after the target pool; the rest stays for activations.
        # A host-only probe at the smallest fraction admits exactly one
        # session and reports its footprint; sessions after the first need
        # no more, because scratch is shared.
        probe = self._build_draft_kv_cache(
            spec,
            target_cache,
            gpu_memory_fraction=_PROBE_MEMORY_FRACTION,
            available_bytes=available_bytes,
            session_capacity=1,
            device=None,
        )
        budget_bytes = probe.memory_budget_bytes * session_capacity
        if budget_bytes < available_bytes:
            fraction = budget_bytes / available_bytes
        else:
            fraction = 1.0
        if allocate_tensors:
            device = target_cache.device
        else:
            device = None
        self.draft_kv_cache = self._build_draft_kv_cache(
            spec,
            target_cache,
            gpu_memory_fraction=fraction,
            available_bytes=available_bytes,
            session_capacity=session_capacity,
            device=device,
        )
        self._draft_kv_spec = spec
        capacity = min(session_capacity, self.draft_kv_cache.session_capacity)
        logger.info(
            "AR-Diffusion speculative draft KV: method=%s layers=%d local_kv_heads=%d head_size=%d capacity=%d",
            self.config.method,
            spec.num_layers,
            spec.num_kv_heads,
            spec.head_size,
            capacity,
        )
        return capacity

    @staticmethod
    def _build_draft_kv_cache(
        spec: ARDiffusionKVCacheSpec,
        target_cache: ARDiffusionKVCache,
        *,
        gpu_memory_fraction: float,
        available_bytes: int,
        session_capacity: int,
        device: torch.device | None,
    ) -> ARDiffusionKVCache:
        return ARDiffusionKVCache(
            dataclasses.replace(target_cache.config, gpu_memory_fraction=gpu_memory_fraction),
            num_layers=spec.num_layers,
            num_kv_heads=spec.num_kv_heads,
            head_size=spec.head_size,
            dtype=target_cache.dtype,
            block_size=target_cache.block_size,
            visibility_block_size=target_cache.visibility_block_size,
            max_model_len=spec.max_model_len,
            available_bytes=available_bytes,
            kv_branches=spec.kv_branches,
            session_capacity=session_capacity,
            cross_attention_lengths=spec.cross_attention_lengths,
            cross_attention_kv_heads=spec.cross_attention_kv_heads,
            frames_per_block=spec.frames_per_block,
            max_scratch_tokens_per_branch=spec.max_scratch_tokens_per_branch,
            model_owned_state_bytes_per_session=spec.model_owned_state_bytes_per_session,
            device=device,
        )

    @contextmanager
    def bind_session(self, session_id: str) -> Iterator[None]:
        """Expose the session's draft state for one runner invocation."""
        if self._bound_session_id is not None:
            raise RuntimeError("A speculative session is already bound.")
        if self.draft_kv_cache is not None and session_id not in self._draft_states:
            spec = self._draft_kv_spec
            assert spec is not None
            adapters = {
                branch.name: self.draft_kv_cache.begin_request(f"ar-draft::{session_id}::{branch.name}")
                for branch in spec.kv_branches
            }
            self._draft_states[session_id] = ARDiffusionKVState(
                self.draft_kv_cache, session_id, adapters, num_layers=spec.num_layers
            )
        self._bound_session_id = session_id
        try:
            yield
        finally:
            self._bound_session_id = None

    def finish_request(self, session_id: str) -> None:
        state = self._draft_states.get(session_id)
        if state is not None:
            state.finish_request(session_id)

    def release_session(self, session_id: str) -> None:
        """Release draft KV and routing state; used by every runner release path."""
        self._routers.pop(session_id, None)
        state = self._draft_states.pop(session_id, None)
        try:
            if state is not None:
                state.release_history(session_id)
        finally:
            self.reset_model_session(session_id)

    # ── chunk execution ───────────────────────────────────────────────────

    @property
    def bound_session_id(self) -> str:
        if self._bound_session_id is None:
            raise RuntimeError("Speculative chunk requested without a bound session.")
        return self._bound_session_id

    @property
    def draft_state(self) -> ARDiffusionKVState:
        state = self._draft_states.get(self.bound_session_id)
        if state is None:
            raise RuntimeError("This speculator has no draft KV pool.")
        return state

    def router(self, session_id: str) -> SpeculativeChunkRouter:
        router = self._routers.get(session_id)
        if router is None:
            router = SpeculativeChunkRouter(self.config)
            self._routers[session_id] = router
        return router

    def run_chunk(self, ops: SpeculativeChunkOps, *, transition: bool) -> tuple[torch.Tensor, ChunkDecision]:
        session_id = self.bound_session_id
        latent, decision = speculate_chunk(self.router(session_id), ops, transition=transition)
        self.total_counts[decision.route] += 1
        logger.debug(
            "AR-Diffusion speculative chunk session=%s route=%s score=%s refine_steps=%d transition_age=%d",
            session_id,
            decision.route.value,
            decision.score,
            decision.refine_steps,
            decision.transition_age,
        )
        total = sum(self.total_counts.values())
        if total % _LOG_INTERVAL_CHUNKS == 0:
            logger.info(
                "AR-Diffusion speculative routes after %d chunks: %s",
                total,
                {route.value: count for route, count in self.total_counts.items()},
            )
        return latent, decision


def build_ar_diffusion_speculator(
    od_config: OmniDiffusionConfig,
    device: torch.device | None,
) -> BaseARDiffusionSpeculator | None:
    """Instantiate the configured speculator, or return ``None`` when disabled."""
    config = resolve_ar_diffusion_speculative_config(od_config)
    if config is None:
        return None
    speculator_cls = resolve_obj_by_qualname(config.speculator_config.speculator_class)
    if not isinstance(speculator_cls, type) or not issubclass(speculator_cls, BaseARDiffusionSpeculator):
        raise TypeError(f"{config.speculator_config.speculator_class} is not a BaseARDiffusionSpeculator subclass.")
    return speculator_cls(od_config, config, device)
