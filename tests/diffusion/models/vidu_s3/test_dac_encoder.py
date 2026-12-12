# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 DAC encoder: the CPU speedups keep the latents' bits."""

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.models.vidu_s3.conditioning import (
    DACEncoderWrapper,
    encode_audio_chunks,
    fold_weight_norm,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@torch.inference_mode()
def test_folded_weight_norm_keeps_the_latents():
    torch.manual_seed(0)
    encoder = DACEncoderWrapper(in_channels=2, latent_dim=8, d_model=8, strides=[2, 4]).eval()
    for name, parameter in encoder.named_parameters():
        if name.endswith(("weight_g", "original0")):
            parameter.mul_(1.3)
    audio = torch.rand(1, 2, 960) * 2 - 1
    expected = encoder(audio)

    fold_weight_norm(encoder)

    assert torch.equal(encoder(audio), expected)
    for layer in encoder.modules():
        if isinstance(layer, nn.Conv1d):
            assert not hasattr(layer, "weight_g")
            assert not nn.utils.parametrize.is_parametrized(layer)


class StridedEncoder:
    """Stands in for the DAC: one latent per 4 samples, on the CPU."""

    device = torch.device("cpu")
    downsampling_ratio = 4

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        return audio[..., ::4] * 2


def test_concurrent_intervals_keep_order_and_crop():
    waveform = torch.arange(80.0).view(1, 1, 80)
    latents = encode_audio_chunks(StridedEncoder(), waveform, range(0, 21, 5), overlap_tokens=2)
    assert torch.equal(latents, waveform[..., ::4] * 2)
