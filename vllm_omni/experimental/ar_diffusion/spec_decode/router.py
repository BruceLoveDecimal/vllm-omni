# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-independent verification policy for speculative AR chunks.

This plays the role of vLLM's rejection sampler: it scores a drafted chunk
against the target's single probe and decides what the chunk commits. Unlike
token speculation the verdict is not binary. A partially wrong chunk is
refined by a few target stages, and the number of stages follows the control
schedule.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import torch

from vllm_omni.experimental.ar_diffusion.spec_decode.config import ARDiffusionSpeculativeConfig


class ChunkRoute(str, Enum):
    ACCEPT = "accept"
    REFINE = "refine"
    REJECT = "reject"
    FALLBACK = "fallback"


@dataclass(frozen=True)
class ChunkPlan:
    """What one chunk runs before its score is known."""

    speculate: bool
    refine_steps: int
    transition_age: int


@dataclass(frozen=True)
class ChunkDecision:
    route: ChunkRoute
    score: float | None
    refine_steps: int
    transition_age: int


def relative_l1_error(draft: torch.Tensor, target: torch.Tensor, *, eps: float = 1e-6) -> float:
    """``||draft - target||_1 / (||target||_1 + eps)`` over every latent element."""
    if draft.shape != target.shape:
        raise ValueError(f"draft and target latents differ in shape: {tuple(draft.shape)} != {tuple(target.shape)}.")
    draft = draft.float()
    target = target.float()
    numerator = (draft - target).abs().sum()
    denominator = target.abs().sum() + eps
    return float(numerator / denominator)


class SpeculativeChunkRouter:
    """Routing state for one session: refine schedule and reject bursts."""

    def __init__(self, config: ARDiffusionSpeculativeConfig) -> None:
        self.config = config
        self._transition_age: int | None = None
        self._reject_streak = 0
        self._fallback_remaining = 0
        self.counts: Counter[ChunkRoute] = Counter()

    def plan(self, *, transition: bool) -> ChunkPlan:
        """Advance the schedule by one chunk.

        The first chunk is always a transition. The schedule advances with the
        chunk position whatever the previous routes were.
        """
        if transition or self._transition_age is None:
            self._transition_age = 0
        else:
            self._transition_age += 1
        schedule = self.config.refine_schedule
        refine_steps = schedule[min(self._transition_age, len(schedule) - 1)]
        if self._fallback_remaining > 0:
            self._fallback_remaining -= 1
            return ChunkPlan(speculate=False, refine_steps=refine_steps, transition_age=self._transition_age)
        return ChunkPlan(speculate=True, refine_steps=refine_steps, transition_age=self._transition_age)

    def decide(self, plan: ChunkPlan, score: float | None) -> ChunkDecision:
        if not plan.speculate:
            decision = ChunkDecision(ChunkRoute.FALLBACK, None, 0, plan.transition_age)
            self.counts[decision.route] += 1
            return decision
        if score is None:
            raise ValueError("A speculated chunk requires a verification score.")
        if score < self.config.tau_accept:
            route = ChunkRoute.ACCEPT
        elif score < self.config.tau_reject:
            route = ChunkRoute.REFINE
        else:
            route = ChunkRoute.REJECT
        if route is ChunkRoute.REJECT:
            self._reject_streak += 1
            burst = self.config.burst_reject_count
            if burst and self._reject_streak >= burst:
                self._fallback_remaining = self.config.burst_fallback_chunks
                self._reject_streak = 0
        else:
            self._reject_streak = 0
        refine_steps = plan.refine_steps if route is ChunkRoute.REFINE else 0
        decision = ChunkDecision(route, score, refine_steps, plan.transition_age)
        self.counts[decision.route] += 1
        return decision


@dataclass(frozen=True)
class SpeculativeChunkOps:
    """Model primitives for one chunk; every latent is the chunk's clean x0.

    ``propose`` drafts the chunk. ``probe`` runs the target once at its final
    denoise stage on the draft state aligned to the target's noise. ``refine``
    restarts the target ``steps`` stages before the end from that aligned
    state (``steps >= 2``; one step is the probe itself). ``generate`` runs the
    target's native sampler with its own noise.
    """

    propose: Callable[[], torch.Tensor]
    probe: Callable[[], torch.Tensor]
    refine: Callable[[int], torch.Tensor]
    generate: Callable[[], torch.Tensor]


def speculate_chunk(
    router: SpeculativeChunkRouter,
    ops: SpeculativeChunkOps,
    *,
    transition: bool,
) -> tuple[torch.Tensor, ChunkDecision]:
    """Produce one chunk's latent and the route that selected it."""
    plan = router.plan(transition=transition)
    if not plan.speculate:
        return ops.generate(), router.decide(plan, None)
    draft = ops.propose()
    probe = ops.probe()
    decision = router.decide(plan, relative_l1_error(draft, probe))
    if decision.route is ChunkRoute.ACCEPT:
        return draft, decision
    if decision.route is ChunkRoute.REFINE:
        if decision.refine_steps == 1:
            return probe, decision
        return ops.refine(decision.refine_steps), decision
    return ops.generate(), decision
