# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Speculative method config for LingBot World draft-and-verify chunks.

Loaded by the runner in every worker, so it must not import the speculator.
"""

from vllm_omni.experimental.ar_diffusion.spec_decode.config import ARDiffusionSpeculatorConfig

LINGBOT_WORLD_DRAFT_METHOD = "lingbot_world_draft"


class LingBotWorldSpeculatorConfig(ARDiffusionSpeculatorConfig):
    speculator_class = "vllm_omni.diffusion.models.lingbot_world.spec_decode.LingBotWorldSpeculator"
    requires_draft_model = True
