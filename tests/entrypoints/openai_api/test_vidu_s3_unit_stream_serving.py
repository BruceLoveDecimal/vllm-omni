# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit and WebSocket serving tests for Vidu S3 unit-streaming on /v1/realtime/video (no DuplexOmni)."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace
from typing import Any

import numpy as np
import pybase64 as base64
import pytest
from fastapi import FastAPI, WebSocket
from PIL import Image
from starlette.testclient import TestClient

from vllm_omni.diffusion.data import DIFFUSION_REQUEST_LIFECYCLE_KEY, DIFFUSION_REQUEST_STARTED
from vllm_omni.diffusion.models.vidu_s3.rollout import (
    AUDIO_SAMPLE_RATE,
    AVATAR_CHUNK_SAMPLES,
    UNIT_AUDIO_KEY,
    UNIT_CONDITION_KEY,
    UNIT_KEY,
    UNIT_PREPARED_KEY,
    UNIT_REFERENCES_KEY,
    UNIT_VIDEO_FRAMES_KEY,
    VIDEO_FPS,
)
from vllm_omni.entrypoints.openai.serving_video_output_stream import OmniStreamingVideoOutputHandler
from vllm_omni.entrypoints.openai.video.vidu_s3_ingress import (
    ViduS3UnitIngress,
    ViduS3UnitSpec,
    _AudioUnitBuffer,
    _VideoUnitBuffer,
    live_vidu_s3_unit_spec,
)
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _png_bytes(color: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buf, format="PNG")
    return buf.getvalue()


def _png_b64(color: tuple[int, int, int] = (40, 80, 120)) -> str:
    return base64.b64encode(_png_bytes(color)).decode("ascii")


def _png_data_url(color: tuple[int, int, int] = (40, 80, 120)) -> str:
    return f"data:image/png;base64,{_png_b64(color)}"


def _stage_config(
    *,
    model_class_name: str = "ViduS3Pipeline",
    streaming_output: bool = True,
    step_execution: bool = True,
    model_variant: str = "avatar-mini",
) -> SimpleNamespace:
    return SimpleNamespace(
        stage_type="diffusion",
        final_output=True,
        final_output_type="video",
        engine_args=SimpleNamespace(
            model_class_name=model_class_name,
            streaming_output=streaming_output,
            step_execution=step_execution,
            model_config={"model_variant": model_variant},
        ),
    )


def test_live_vidu_s3_unit_spec_detection():
    avatar_stage = _stage_config(model_variant="avatar-mini")
    editing_stage = _stage_config(model_variant="editing-pro")
    non_stream = _stage_config(streaming_output=False)
    other_model = _stage_config(model_class_name="Wan22Pipeline")

    assert live_vidu_s3_unit_spec(SimpleNamespace(), [avatar_stage]) == ViduS3UnitSpec(
        task="avatar", variant="avatar-mini"
    )
    assert live_vidu_s3_unit_spec(SimpleNamespace(), [editing_stage]) == ViduS3UnitSpec(
        task="editing", variant="editing-pro"
    )
    assert live_vidu_s3_unit_spec(SimpleNamespace(), [non_stream]) is None
    assert live_vidu_s3_unit_spec(SimpleNamespace(), [other_model]) is None


def test_audio_unit_buffer_framing_and_flush():
    buf = _AudioUnitBuffer()
    half = np.full(AVATAR_CHUNK_SAMPLES // 2, 0.25, dtype="<f4").tobytes()
    assert buf.append(half) == []
    assert buf.buffered_bytes == len(half)

    units = buf.append(half)
    assert len(units) == 1
    assert units[0].shape == (AVATAR_CHUNK_SAMPLES,)
    assert np.allclose(units[0], 0.25)
    assert buf.buffered_bytes == 0

    # pcm16 conversion + flush padding
    pcm16_quarter = np.full(AVATAR_CHUNK_SAMPLES // 4, 16384, dtype="<i2").tobytes()
    flushed = buf.append(pcm16_quarter, audio_format="pcm16", flush=True)
    assert len(flushed) == 1
    assert np.allclose(flushed[0][: AVATAR_CHUNK_SAMPLES // 4], 0.5, atol=1e-4)
    assert not flushed[0][AVATAR_CHUNK_SAMPLES // 4 :].any()

    with pytest.raises(ValueError, match="48000 Hz"):
        buf.append(half, sample_rate_hz=16000)


def test_video_unit_buffer_cadence_and_scene_switch():
    buf = _VideoUnitBuffer()
    f0, f1, f2, f3, f4, f5 = [bytes([i]) for i in range(6)]
    # Opening unit is 1 frame, remaining 2 stay buffered for the next 4-frame unit.
    emitted = buf.append([f0, f1, f2])
    assert emitted == [([f0], None)]
    assert buf.buffered_frames == 2

    # Condition ready triggers immediate 1-frame switch consuming f1, keeping f2 in camera order.
    switched = buf.switch(revision=7)
    assert switched == ([f1], 7)
    assert buf.buffered_frames == 1

    # Next 3 frames complete the 4-frame post-switch unit [f2, f3, f4, f5].
    emitted = buf.append([f3, f4, f5])
    assert emitted == [([f2, f3, f4, f5], None)]
    assert buf.buffered_frames == 0

    # When buffer is empty, switch arms the next append to emit a 1-frame switch head.
    assert buf.switch(revision=8) is None
    emitted = buf.append([f0, f1])
    assert emitted == [([f0], 8)]
    assert buf.buffered_frames == 1
    assert buf.clear() == len(f1)
    assert buf.buffered_frames == 0


class _FakeViduEngine:
    """In-memory AsyncOmni stand-in driving Vidu S3 unit interactions over /v1/realtime/video."""

    def __init__(self, task: str) -> None:
        self.task = task
        self.stage_configs = [_stage_config(model_variant=f"{task}-mini")]
        self.default_sampling_params_list = [OmniDiffusionSamplingParams(num_inference_steps=1, fps=VIDEO_FPS)]
        self.opened_prompts: list[dict[str, Any]] = []
        self.opened_params: list[OmniDiffusionSamplingParams] = []
        self.interactions: list[dict[str, Any]] = []
        self.aborted: list[str] = []
        self._queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    async def abort(self, request_id: str, **_kwargs: Any) -> None:
        self.aborted.append(request_id)
        await self._queue.put(None)

    async def submit_interaction_async(self, request_id: str, *, interaction: dict[str, Any], **_kwargs: Any) -> None:
        del request_id
        self.interactions.append(interaction)
        await self._queue.put(interaction)

    def _media_output(
        self,
        request_id: str,
        *,
        num_frames: int,
        frame_start: int,
        chunk_index: int,
        updates: list[dict[str, Any]] | None = None,
    ) -> OmniRequestOutput:
        frames = np.zeros((num_frames, 32, 32, 3), dtype=np.uint8)
        metadata: dict[str, Any] = {
            "video": {"fps": float(VIDEO_FPS)},
            "vidu_s3": {
                "task": self.task,
                "variant": f"{self.task}-mini",
                "chunk_index": chunk_index,
                "frame_start": frame_start,
                "num_frames": num_frames,
                **({"updates": updates} if updates else {}),
            },
        }
        mm: dict[str, Any] = {"metadata": metadata}
        if self.task == "avatar":
            samples = num_frames * (AUDIO_SAMPLE_RATE // VIDEO_FPS)
            mm["audio"] = np.zeros((samples, 2), dtype=np.float32)
            metadata["audio"] = {"sample_rate": AUDIO_SAMPLE_RATE}
            metadata["vidu_s3"]["audio_samples"] = samples
        return OmniRequestOutput(
            stage_id=0,
            final_output_type="video",
            request_id=request_id,
            images=[frames],
            _multimodal_output=mm,
            finished=False,
        )

    async def generate(self, *, prompt: dict[str, Any], request_id: str, sampling_params_list: list[Any]):
        self.opened_prompts.append(prompt)
        self.opened_params.append(sampling_params_list[0])
        # Lifecycle started notice sets ingress.engine_ready.
        yield OmniRequestOutput(
            stage_id=0,
            final_output_type="video",
            request_id=request_id,
            finished=False,
            _custom_output={DIFFUSION_REQUEST_LIFECYCLE_KEY: DIFFUSION_REQUEST_STARTED},
        )
        opening = prompt["multi_modal_data"][UNIT_KEY]
        chunk_index = 0
        frame_start = 0
        pending_updates: list[dict[str, Any]] = []

        if "prepare" in opening:
            yield OmniRequestOutput(
                stage_id=0,
                final_output_type="video",
                request_id=request_id,
                finished=False,
                _custom_output={UNIT_PREPARED_KEY: True},
            )
        else:
            # Editing opening 1-frame unit renders immediately.
            yield self._media_output(request_id, num_frames=1, frame_start=frame_start, chunk_index=chunk_index)
            chunk_index += 1
            frame_start += 1

        while True:
            interaction = await self._queue.get()
            if interaction is None:
                return
            unit = interaction["event"]["multi_modal_data"][UNIT_KEY]
            if "prepare" in unit:
                rev = unit["revision"]
                if self.task == "avatar":
                    if unit.get("reset_kv"):
                        pending_updates.append({"type": "kv.reset", "revision": rev, "chunk_seq": chunk_index})
                        yield OmniRequestOutput(
                            stage_id=0,
                            final_output_type="video",
                            request_id=request_id,
                            finished=False,
                            _custom_output={
                                UNIT_PREPARED_KEY: True,
                                UNIT_CONDITION_KEY: {"revision": rev, "ready": True, "kv_reset": True},
                            },
                        )
                    else:
                        pending_updates.append({"type": "prompt.applied", "revision": rev, "chunk_seq": chunk_index})
                        yield OmniRequestOutput(
                            stage_id=0,
                            final_output_type="video",
                            request_id=request_id,
                            finished=False,
                            _custom_output={UNIT_PREPARED_KEY: True},
                        )
                else:
                    yield OmniRequestOutput(
                        stage_id=0,
                        final_output_type="video",
                        request_id=request_id,
                        finished=False,
                        _custom_output={
                            UNIT_PREPARED_KEY: True,
                            UNIT_CONDITION_KEY: {"revision": rev, "ready": True},
                        },
                    )
                continue

            if self.task == "avatar":
                is_head = chunk_index == 0 or any(u["type"] == "kv.reset" for u in pending_updates)
                n_frames = 13 if is_head else 12
                yield self._media_output(
                    request_id,
                    num_frames=n_frames,
                    frame_start=frame_start,
                    chunk_index=chunk_index,
                    updates=pending_updates or None,
                )
                pending_updates = []
                chunk_index += 1
                frame_start += n_frames
            else:
                switching = "switch_revision" in unit
                n_frames = 1 if switching else 4
                updates = (
                    [{"type": "editing.switched", "revision": unit["switch_revision"], "chunk_seq": chunk_index}]
                    if switching
                    else None
                )
                yield self._media_output(
                    request_id,
                    num_frames=n_frames,
                    frame_start=frame_start,
                    chunk_index=chunk_index,
                    updates=updates,
                )
                chunk_index += 1
                frame_start += n_frames


def _make_app(engine: _FakeViduEngine) -> FastAPI:
    handler = OmniStreamingVideoOutputHandler(
        engine_client=engine,  # type: ignore[arg-type]
        stage_configs=engine.stage_configs,
        vidu_s3_spec=live_vidu_s3_unit_spec(engine, engine.stage_configs),
    )
    app = FastAPI()

    @app.websocket("/v1/realtime/video")
    async def ws_endpoint(websocket: WebSocket) -> None:
        await handler.handle_session(websocket)

    return app


def _recv_until(ws, expected_type: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seen: list[dict[str, Any]] = []
    for _ in range(32):
        msg = ws.receive_json()
        seen.append(msg)
        if msg.get("type") == "video.chunk_metadata":
            _ = ws.receive_bytes()
        if msg.get("type") == expected_type:
            return msg, seen
        if msg.get("type") == "error":
            raise AssertionError(f"Unexpected error frame while waiting for {expected_type!r}: {msg}")
    raise AssertionError(f"Did not receive {expected_type!r}; saw {seen}")


def test_avatar_unit_stream_hot_reload_and_kv_reset_without_duplex():
    engine = _FakeViduEngine("avatar")
    client = TestClient(_make_app(engine))

    with client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json(
            {
                "type": "session.start",
                "stream_mode": "unit",
                "prompt": "A person speaks calmly.",
                "image_reference": {"image_url": _png_data_url((10, 20, 30))},
            }
        )
        started = ws.receive_json()
        assert started["type"] == "video.start"
        assert started["vidu_s3"]["task"] == "avatar"
        assert started["vidu_s3"]["stream_mode"] == "unit"

        # 1) Send first audio unit via base64 JSON.
        pcm = np.full(AVATAR_CHUNK_SAMPLES, 0.2, dtype="<f4").tobytes()
        ws.send_json(
            {
                "type": "session.unit.append",
                "event_id": "a0",
                "audio": base64.b64encode(pcm).decode("ascii"),
            }
        )
        queued, _ = _recv_until(ws, "session.unit.queued")
        assert queued["units_queued"] == 1
        meta0, _ = _recv_until(ws, "video.chunk_metadata")
        assert meta0["num_frames"] == 13
        assert meta0["frame_start"] == 0

        # 2) Hot-reload prompt without resetting KV, then send second unit via binary frame.
        ws.send_json({"type": "session.condition.update", "event_id": "c1", "prompt": "Smiling warmly."})
        cond_ack, _ = _recv_until(ws, "session.condition.queued")
        assert cond_ack["revision"] == 1 and cond_ack["reset_kv"] is False

        ws.send_json({"type": "session.unit.append", "event_id": "a1", "binary": True})
        ws.send_bytes(pcm)
        meta1, _ = _recv_until(ws, "video.chunk_metadata")
        assert meta1["num_frames"] == 12
        assert meta1["frame_start"] == 13
        assert meta1["model"]["vidu_s3"]["updates"] == [{"type": "prompt.applied", "revision": 1, "chunk_seq": 1}]

        # 3) Mid-stream KV reset with replacement portrait and new prompt.
        ws.send_json(
            {
                "type": "session.kv.reset",
                "event_id": "r1",
                "prompt": "New portrait speaking.",
                "image_reference": _png_data_url((200, 50, 50)),
            }
        )
        ready, _ = _recv_until(ws, "session.condition.ready")
        assert ready["revision"] == 2 and ready["ready"] is True and ready["kv_reset"] is True

        ws.send_json({"type": "session.unit.append", "event_id": "a2", "binary": True})
        ws.send_bytes(pcm)
        meta2, _ = _recv_until(ws, "video.chunk_metadata")
        assert meta2["num_frames"] == 13
        assert meta2["frame_start"] == 25
        assert meta2["model"]["vidu_s3"]["updates"] == [{"type": "kv.reset", "revision": 2, "chunk_seq": 2}]

        ws.send_json({"type": "session.stop"})
        done, _ = _recv_until(ws, "session.done")
        assert done["stopped"] is True

    assert engine.opened_params[0].emit_request_lifecycle is True
    assert len(engine.opened_prompts) == 1
    assert engine.interactions[1]["event"]["multi_modal_data"][UNIT_KEY] == {"prepare": "Smiling warmly.", "revision": 1}
    reset_unit = engine.interactions[3]["event"]["multi_modal_data"][UNIT_KEY]
    assert reset_unit["reset_kv"] is True and reset_unit["revision"] == 2 and UNIT_REFERENCES_KEY in reset_unit


def test_editing_unit_stream_scene_switch_and_kv_reset_without_duplex():
    engine = _FakeViduEngine("editing")
    client = TestClient(_make_app(engine))

    with client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json(
            {
                "type": "session.start",
                "stream_mode": "unit",
                "prompt": "Keep the jacket blue.",
                "image_reference": [
                    {"image_url": _png_data_url((10, 20, 200))},
                    {"image_url": _png_data_url((20, 40, 220))},
                ],
            }
        )
        started = ws.receive_json()
        assert started["type"] == "video.start"
        assert started["vidu_s3"]["task"] == "editing"

        # Pre-open condition update mutates the opening state in place without engine RPC.
        ws.send_json({"type": "session.condition.update", "prompt": "Make the jacket crimson."})
        pre_ack = ws.receive_json()
        assert pre_ack["type"] == "session.condition.queued" and pre_ack["ready"] is True

        # Opening 1-frame head opens the engine request and renders 1 frame.
        ws.send_json({"type": "session.unit.append", "video_frames": [_png_b64((1, 2, 3))]})
        meta0, _ = _recv_until(ws, "video.chunk_metadata")
        assert meta0["num_frames"] == 1 and meta0["frame_start"] == 0

        # Next 4 frames render a 4-frame chunk.
        ws.send_json({"type": "session.unit.append", "video_frames": [_png_b64((i, i, i)) for i in range(4)]})
        meta1, _ = _recv_until(ws, "video.chunk_metadata")
        assert meta1["num_frames"] == 4 and meta1["frame_start"] == 1

        # Buffer 2 partial frames, then trigger scene switch (prompt + new reference -> KV reset).
        ws.send_json({"type": "session.unit.append", "video_frames": [_png_b64((50, 0, 0)), _png_b64((60, 0, 0))]})
        partial_ack, _ = _recv_until(ws, "session.unit.queued")
        assert partial_ack["units_queued"] == 0 and partial_ack["buffered_frames"] == 2

        ws.send_json(
            {
                "type": "session.condition.update",
                "prompt": "Turn the room into snow.",
                "image_reference": [_png_data_url((250, 250, 255))],
            }
        )
        # Pipeline prepares -> sends condition.ready -> handler immediately pops 1 buffered frame with switch_revision!
        meta_switch, seen = _recv_until(ws, "video.chunk_metadata")
        assert any(m.get("type") == "session.condition.ready" and m.get("ready") is True for m in seen)
        assert meta_switch["num_frames"] == 1
        assert meta_switch["frame_start"] == 5
        assert meta_switch["model"]["vidu_s3"]["updates"] == [
            {"type": "editing.switched", "revision": 2, "chunk_seq": 2}
        ]

        # 1 frame remained buffered; sending 3 more completes the next 4-frame unit seamlessly.
        ws.send_json({"type": "session.unit.append", "video_frames": [_png_b64((70, 0, 0))] * 3})
        meta_post, _ = _recv_until(ws, "video.chunk_metadata")
        assert meta_post["num_frames"] == 4 and meta_post["frame_start"] == 6

        ws.send_json({"type": "session.stop"})
        done, _ = _recv_until(ws, "session.done")
        assert done["stopped"] is True

    # Opening prompt carried the pre-open updated prompt and both references.
    assert engine.opened_prompts[0]["prompt"] == "Make the jacket crimson."
    assert len(engine.opened_prompts[0]["multi_modal_data"][UNIT_KEY][UNIT_REFERENCES_KEY]) == 2
    switch_unit = engine.interactions[2]["event"]["multi_modal_data"][UNIT_KEY]
    assert switch_unit["switch_revision"] == 2
    assert len(switch_unit[UNIT_VIDEO_FRAMES_KEY]) == 1


def test_unit_mode_rejected_without_vidu_s3_spec():
    engine = _FakeViduEngine("avatar")
    handler = OmniStreamingVideoOutputHandler(engine_client=engine, stage_configs=engine.stage_configs)  # type: ignore[arg-type]
    app = FastAPI()

    @app.websocket("/v1/realtime/video")
    async def ws_endpoint(websocket: WebSocket) -> None:
        await handler.handle_session(websocket)

    client = TestClient(app)
    with client.websocket_connect("/v1/realtime/video") as ws:
        ws.send_json({"type": "session.start", "stream_mode": "unit", "prompt": "hello"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert "realtime Vidu S3" in err["message"]


def test_ingress_rejects_cross_modality_appends():
    avatar = ViduS3UnitIngress(
        ViduS3UnitSpec(task="avatar", variant="avatar-mini"),
        request_id="req-1",
        prompt="hi",
        reference_bytes=[_png_bytes()],
    )
    with pytest.raises(ValueError, match="audio only"):
        avatar.receive_append({"video_frames": [_png_b64()]})

    editing = ViduS3UnitIngress(
        ViduS3UnitSpec(task="editing", variant="editing-mini"),
        request_id="req-2",
        prompt="hi",
        reference_bytes=[_png_bytes()],
    )
    with pytest.raises(ValueError, match="video_frames only"):
        editing.receive_append({"audio": base64.b64encode(b"\x00\x00\x00\x00").decode("ascii")})
