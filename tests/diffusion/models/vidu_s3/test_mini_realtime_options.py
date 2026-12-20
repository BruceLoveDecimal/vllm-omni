# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Validation of the Mini options that shorten the backbone's work."""

import pytest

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
