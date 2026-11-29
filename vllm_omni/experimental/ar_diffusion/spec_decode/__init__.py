# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Speculative chunk generation for AR-Diffusion world models (SpecWM)."""

from vllm_omni.experimental.ar_diffusion.spec_decode.config import (
    AR_DIFFUSION_SPECULATIVE_CONFIG_KEY,
    ARDiffusionSpeculativeConfig,
    ARDiffusionSpeculatorConfig,
    get_ar_diffusion_speculator_config,
    register_ar_diffusion_speculative_method,
    resolve_ar_diffusion_speculative_config,
)
from vllm_omni.experimental.ar_diffusion.spec_decode.router import (
    ChunkDecision,
    ChunkPlan,
    ChunkRoute,
    SpeculativeChunkOps,
    SpeculativeChunkRouter,
    relative_l1_error,
    speculate_chunk,
)
from vllm_omni.experimental.ar_diffusion.spec_decode.speculator import (
    BaseARDiffusionSpeculator,
    build_ar_diffusion_speculator,
)

__all__ = [
    "AR_DIFFUSION_SPECULATIVE_CONFIG_KEY",
    "ARDiffusionSpeculativeConfig",
    "ARDiffusionSpeculatorConfig",
    "BaseARDiffusionSpeculator",
    "ChunkDecision",
    "ChunkPlan",
    "ChunkRoute",
    "SpeculativeChunkOps",
    "SpeculativeChunkRouter",
    "build_ar_diffusion_speculator",
    "get_ar_diffusion_speculator_config",
    "register_ar_diffusion_speculative_method",
    "relative_l1_error",
    "resolve_ar_diffusion_speculative_config",
    "speculate_chunk",
]
