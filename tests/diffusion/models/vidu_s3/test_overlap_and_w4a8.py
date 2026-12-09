# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Vidu S3 async collective helpers, Refiner head-split USP, and W4A8 tile config."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.vidu_s3.dense_refiner import RefinerAttention
from vllm_omni.diffusion.models.vidu_s3.kernels.gemm import _w4a8_tile_config
from vllm_omni.diffusion.models.vidu_s3.utils import (
    all_reduce_async,
    gather_sequence_async,
    heads_to_sequence_async,
    reduce_scatter_sequence_async,
    sequence_to_heads_async,
)


@pytest.mark.parametrize(("cp_size", "heads"), [(2, 32), (4, 32), (4, 16)])
def test_refiner_head_split_weights_and_merge_exact_order(cp_size: int, heads: int) -> None:
    """Head-split Group A/B weight slicing and output interleaving must preserve exact canonical head order."""
    local_heads = heads // cp_size
    half_h = local_heads // 2
    head_dim = 8
    hidden = heads * head_dim

    # Verify weight slicing puts each rank's first/second half of local heads into A/B.
    weight = torch.arange(3 * hidden * 4, dtype=torch.float32).reshape(3 * hidden, 4)
    w_a, w_b = RefinerAttention._split_head_weights(weight, cp_size, half_h)
    assert w_a.shape == (3 * hidden // 2, 4)
    assert w_b.shape == (3 * hidden // 2, 4)

    # Verify head output interleaving restores canonical [local_tokens, heads, B, head_dim].
    local_tokens, batch = 6, 1
    canonical = torch.arange(local_tokens * heads * batch * head_dim, dtype=torch.float32).reshape(
        local_tokens, heads, batch, head_dim
    )
    grouped = canonical.view(local_tokens, cp_size, 2, half_h, batch, head_dim)
    local_a = grouped[:, :, 0].reshape(local_tokens, cp_size * half_h, batch, head_dim)
    local_b = grouped[:, :, 1].reshape(local_tokens, cp_size * half_h, batch, head_dim)
    merged = RefinerAttention._merge_head_halves(local_a, local_b, cp_size)
    assert torch.equal(merged, canonical)


def test_async_collectives_noop_when_group_none() -> None:
    x = torch.randn(10, 4, 8)
    assert torch.equal(gather_sequence_async(x, (10,), None).wait(), x)
    assert torch.equal(reduce_scatter_sequence_async(x, (10,), None).wait(), x)
    assert torch.equal(sequence_to_heads_async(x, (10,), None).wait(), x)
    assert torch.equal(heads_to_sequence_async(x, (10,), None).wait(), x)
    assert torch.equal(all_reduce_async(x, None).wait(), x)


@pytest.mark.parametrize(
    ("m", "n", "padded_k", "expected"),
    [
        (3096, 4096, 4096, (64, 128, 128, 8, 3)),
        (1014, 1024, 4096, (64, 128, 128, 8, 3)),
        (64, 64, 1024, (64, 64, 128, 4, 3)),
        (48, 4096, 4096, (32, 64, 128, 4, 3)),
        (25, 4096, 4096, (16, 64, 128, 4, 3)),
        (256, 256, 128, (64, 128, 64, 8, 3)),
    ],
)
def test_w4a8_tile_config(m: int, n: int, padded_k: int, expected: tuple[int, int, int, int, int]) -> None:
    assert _w4a8_tile_config(m, n, padded_k) == expected
