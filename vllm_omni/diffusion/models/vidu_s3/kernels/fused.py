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


@triton.jit
def _affine_quantize_kernel(
    X,
    GATE,
    RESIDUAL,
    SCALE,
    SELECTOR,
    SUM,
    OUT,
    OUT_SCALE,
    GATE_STRIDE,
    SCALE_STRIDE,
    OUT_SCALE_STRIDE,
    WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    HAS_SELECTOR: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < WIDTH
    level = tl.load(SELECTOR + row).to(tl.int64) if HAS_SELECTOR else 0
    value = tl.load(X + row * WIDTH + cols, mask, other=0)
    if HAS_RESIDUAL:
        update = value.to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(update * update, axis=0) * (1.0 / WIDTH) + 1.0e-6)
        gate = tl.load(GATE + level * GATE_STRIDE + cols, mask, other=0).to(tl.float32)
        delta = (update * inv_rms * gate).to(SUM.dtype.element_ty)
        value = tl.load(RESIDUAL + row * WIDTH + cols, mask, other=0) + delta
        tl.store(SUM + row * WIDTH + cols, value, mask)
    x = value.to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / WIDTH) + 1.0e-6)
    scale = tl.load(SCALE + level * SCALE_STRIDE + cols, mask, other=0).to(tl.float32)
    scaled = (x * inv_rms * scale).to(X.dtype.element_ty).to(tl.float32)
    if GROUP_SIZE == 0:
        step = tl.maximum(tl.max(tl.abs(scaled), axis=0), 1.0e-12) * (1.0 / 448.0)
        quantized = tl.minimum(tl.maximum(scaled * (1.0 / step), -448.0), 448.0).to(tl.float8e4nv)
        tl.store(OUT_SCALE + row, step)
        tl.store(OUT + row * WIDTH + cols, quantized, mask)
    else:
        groups = tl.reshape(scaled, (BLOCK // GROUP_SIZE, GROUP_SIZE))
        steps = tl.maximum(tl.max(tl.abs(groups), axis=1), 1.0e-6) * (1.0 / 127.0)
        quantized = libdevice.nearbyint(tl.div_rn(groups, steps[:, None]))
        quantized = tl.minimum(tl.maximum(quantized, -127.0), 127.0).to(tl.int8)
        tl.store(OUT_SCALE + tl.arange(0, BLOCK // GROUP_SIZE) * OUT_SCALE_STRIDE + row, steps)
        tl.store(OUT + row * WIDTH + tl.reshape(cols, (BLOCK // GROUP_SIZE, GROUP_SIZE)), quantized)


def refiner_affine_quantize(
    x: Tensor,
    scale: Tensor,
    *,
    group_size: int = 0,
    gate: Tensor | None = None,
    residual: Tensor | None = None,
    selector: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return ``(value, quantized, scales)``: the quantized rows of ``refiner_affine(value, scale)``.

    ``value`` is *x*, or ``refiner_affine(x, gate, residual)`` when a residual
    is given. One launch replaces both of them and the quantization: INT8 in
    groups of *group_size* columns, or FP8 with one scale per row when it is 0.
    """
    width = x.shape[-1]
    rows = x.numel() // width
    x = x.contiguous()
    if group_size and (width % group_size or width & (width - 1)):
        raise ValueError("Grouped INT8 rows need a power-of-two width divisible by group_size")
    value = x if residual is None else torch.empty_like(x)
    quantized = torch.empty((rows, width), device=x.device, dtype=torch.int8 if group_size else torch.float8_e4m3fn)
    scale_shape = (width // group_size, (rows + 3) // 4 * 4) if group_size else (rows, 1)
    scales = torch.empty(scale_shape, device=x.device, dtype=torch.float32)
    if rows:
        with current_omni_platform.device(x.device):
            _affine_quantize_kernel[(rows,)](
                x,
                x if gate is None else gate,
                x if residual is None else residual.contiguous(),
                scale,
                x if selector is None else selector,
                value,
                quantized,
                scales,
                0 if selector is None or gate is None else gate.stride(0),
                0 if selector is None else scale.stride(0),
                scales.stride(0),
                WIDTH=width,
                GROUP_SIZE=group_size,
                HAS_RESIDUAL=residual is not None,
                HAS_SELECTOR=selector is not None,
                BLOCK=triton.next_power_of_2(width),
                num_warps=8,
                enable_fp_fusion=False,
            )
    return value, quantized, scales
