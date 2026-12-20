# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803
"""Single-launch forms of elementwise expressions in the Vidu S3 blocks."""

from __future__ import annotations

import torch
from torch import Tensor
from vllm.triton_utils import tl, triton
from vllm.triton_utils import tldevice as libdevice

from vllm_omni.platforms import current_omni_platform


@triton.jit
def _swiglu(X, OUT, NUMEL, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offsets < NUMEL
    row = offsets // WIDTH
    column = offsets - row * WIDTH
    gate = tl.load(X + row * (2 * WIDTH) + column, valid, other=0).to(tl.float32)
    up = tl.load(X + row * (2 * WIDTH) + WIDTH + column, valid, other=0).to(tl.float32)
    hidden = tl.div_rn(gate, 1.0 + libdevice.exp(-gate))
    tl.store(OUT + offsets, (hidden * up).to(OUT.dtype.element_ty, fp_downcast_rounding="rtne"), valid)


def swiglu(x: Tensor) -> Tensor:
    """Return ``silu(gate) * up`` for ``x = [gate | up]`` on the last dimension, in ``x``'s dtype.

    Bit-identical to ``(F.silu(gate.float()) * up.float()).to(x.dtype)`` on CUDA:
    torch computes SiLU as ``x / (1 + exp(-x))`` and the kernel keeps that form
    with a correctly rounded division.
    """
    flat = x.reshape(-1, x.shape[-1])
    if not flat.is_contiguous():
        flat = flat.contiguous()
    rows, width = flat.shape[0], flat.shape[1] // 2
    out = torch.empty((rows, width), device=x.device, dtype=x.dtype)
    if rows:
        with current_omni_platform.device(x.device):
            _swiglu[(triton.cdiv(rows * width, 1024),)](
                flat, out, rows * width, width, 1024, num_warps=4, enable_fp_fusion=False
            )
    return out.reshape(*x.shape[:-1], width)


@triton.jit
def _norm_scale(X, SCALE, RESIDUAL, OUT, WIDTH: tl.constexpr, HAS_RESIDUAL: tl.constexpr, BLOCK: tl.constexpr):
    dtype = OUT.dtype.element_ty
    start = tl.program_id(0).to(tl.int64) * WIDTH
    columns = tl.arange(0, BLOCK)
    valid = columns < WIDTH
    x = tl.load(X + start + columns, valid, other=0).to(tl.float32)
    inverse = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / WIDTH) + 1.0e-6)
    normed = (x * inverse).to(dtype).to(tl.float32)
    out = (normed * tl.load(SCALE + columns, valid, other=0).to(tl.float32)).to(dtype)
    if HAS_RESIDUAL:
        residual = tl.load(RESIDUAL + start + columns, valid, other=0).to(tl.float32)
        out = (residual + out.to(tl.float32)).to(dtype)
    tl.store(OUT + start + columns, out, valid)


def norm_scale(x: Tensor, scale: Tensor, residual: Tensor | None = None) -> Tensor:
    """Return ``residual + rms_norm(x) * scale`` in one launch.

    Every intermediate is rounded to ``x``'s dtype, as separate torch operators
    would. The mean square is summed in another order, so an element can differ
    from them by one rounding step.
    """
    width = x.shape[-1]
    rows = x.numel() // width
    x = x.contiguous()
    out = torch.empty_like(x)
    if rows:
        with current_omni_platform.device(x.device):
            _norm_scale[(rows,)](
                x,
                scale.contiguous(),
                x if residual is None else residual.contiguous(),
                out,
                WIDTH=width,
                HAS_RESIDUAL=residual is not None,
                BLOCK=triton.next_power_of_2(width),
                num_warps=8,
                enable_fp_fusion=False,
            )
    return out
