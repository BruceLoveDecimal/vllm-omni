# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Validation of the Mini options that shorten the backbone's work."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.vidu_s3.dense_refiner import ViduS3DenseRefiner
from vllm_omni.diffusion.models.vidu_s3.layers import Int8Linear
from vllm_omni.diffusion.models.vidu_s3.pipeline_vidu_s3 import (
    _parse_backbone_timesteps,
    _parse_kv_window_frames,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_backbone_options_are_validated():
    assert _parse_backbone_timesteps(None, "pro") is None
    assert _parse_backbone_timesteps([0, 0.75, 1], "mini") == (0.0, 0.75, 1.0)
    with pytest.raises(ValueError, match="only supported for Mini"):
        _parse_backbone_timesteps([0, 1], "pro")
    with pytest.raises(ValueError, match="list of numbers"):
        _parse_backbone_timesteps("0,1", "mini")
    assert _parse_kv_window_frames(6, "avatar", "mini") == 6
    assert _parse_kv_window_frames(4, "editing", "mini") == 4
    for value, task in ((5, "avatar"), (18, "avatar"), (7, "editing"), (0, "editing"), (3.0, "avatar")):
        with pytest.raises(ValueError, match="kv_window_frames"):
            _parse_kv_window_frames(value, task, "mini")
    with pytest.raises(ValueError, match="only supported for Mini"):
        _parse_kv_window_frames(6, "avatar", "pro")


@pytest.mark.parametrize(("columns", "group_size"), [(1024, 256), (640, 256)])
def test_widen_groups_keeps_the_weight_within_one_step(columns, group_size):
    layer = Int8Linear(columns, 8, group_size=64)
    generator = torch.Generator().manual_seed(3)
    layer.weight.copy_(torch.randint(-127, 128, layer.weight.shape, dtype=torch.int8, generator=generator))
    layer.weight_scale.copy_(torch.rand(layer.weight_scale.shape, generator=generator) + 0.1)
    before = layer.weight.float() * layer.weight_scale.repeat_interleave(64, dim=1)
    layer.widen_groups(group_size)
    steps = layer._wide_scale_t.t().repeat_interleave(group_size, dim=1)[:, :columns]
    assert layer.group_size == group_size
    assert layer._wide_scale_t.shape == (-(-columns // group_size), 8)
    assert layer.weight.shape == (8, columns)
    assert ((layer.weight.float() * steps - before).abs() <= steps * 0.5001).all()


@pytest.mark.parametrize(
    ("layers", "cp_group", "fused"),
    [
        ([], None, False),
        ([(64, 128)], None, False),
        ([(64, 256)], None, True),
        ([(64, 256)], "group", False),
    ],
)
def test_refiner_fuses_blocks_only_when_every_product_takes_quantized_rows(layers, cp_group, fused):
    block = torch.nn.Module()
    block.layers = torch.nn.ModuleList(Int8Linear(columns, rows, group_size=64) for rows, columns in layers)
    for layer in block.layers:
        if layer.weight.shape[1] == 256:
            layer.enable_sm90_int8()
    ViduS3DenseRefiner._fuse_blocks(SimpleNamespace(vidu_blocks=[block], cp_group=cp_group))
    assert block.fused is fused
