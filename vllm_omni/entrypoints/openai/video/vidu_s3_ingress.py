# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit-streaming ingress for Vidu S3 over ``/v1/realtime/video`` (without DuplexOmni).

Drives ``ViduS3Pipeline`` directly through ``AsyncOmni.generate`` and
``AsyncOmni.submit_interaction_async``:

* Avatar: buffers 48 kHz mono PCM into exact 0.5 s (24,000-sample) units;
  opens the rollout with a portrait prefill head; supports non-blocking prompt
  hot-reload and mid-stream KV reset (optionally replacing the portrait).
* Editing: buffers incoming JPEG/PNG camera frames into a 1-frame head unit
  followed by 4-frame units; supports non-blocking prompt/reference hot-reload
  and mid-stream KV reset that seamlessly switches to a fresh 1-frame head
  without disconnecting the stream or breaking the fMP4 timeline.
"""

from __future__ import annotations

import asyncio
import binascii
import io
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pybase64 as base64
from PIL import Image

from vllm_omni.diffusion.models.vidu_s3.rollout import (
    AUDIO_SAMPLE_RATE,
    AVATAR_CHUNK_SAMPLES,
    EDITING_FIRST_UNIT_FRAMES,
    EDITING_MAX_REFERENCE_IMAGES,
    EDITING_UNIT_FRAMES,
    UNIT_AUDIO_KEY,
    UNIT_KEY,
    UNIT_REFERENCES_KEY,
    UNIT_VIDEO_FRAMES_KEY,
    VIDEO_FPS,
)
from vllm_omni.entrypoints.openai.protocol.videos import (
    FileImageReference,
    UrlImageReference,
    VideoGenerationRequest,
)
from vllm_omni.entrypoints.openai.serving_video import _config_value, _stage_diffusion_model_class_name
from vllm_omni.entrypoints.openai.utils import get_stage_type, resolve_diffusion_od_config
from vllm_omni.inputs.data import OmniInteractionEvent, OmniInteractionPrompt

_AUDIO_UNIT_BYTES = AVATAR_CHUNK_SAMPLES * 4  # float32 mono, 48 kHz, 0.5 s
_MAX_PENDING_AUDIO_BYTES = 16 * _AUDIO_UNIT_BYTES
_MAX_PENDING_VIDEO_FRAMES = 32


@dataclass(frozen=True, slots=True)
class ViduS3UnitSpec:
    """Resolved deployment spec for a realtime Vidu S3 stage."""

    task: Literal["avatar", "editing"]
    variant: str


def live_vidu_s3_unit_spec(engine_client: Any, stage_configs: list[Any] | None) -> ViduS3UnitSpec | None:
    """Return a :class:`ViduS3UnitSpec` when the served diffusion stage is realtime Vidu S3."""
    config = resolve_diffusion_od_config(None, engine_client)
    stages = stage_configs or getattr(engine_client, "stage_configs", None) or ()
    stage = next((s for s in stages if get_stage_type(s) == "diffusion"), None)
    architecture = _config_value(config, "model_class_name") or _stage_diffusion_model_class_name(stage)
    if architecture != "ViduS3Pipeline":
        return None

    def option(name: str) -> Any:
        for source in (config, _config_value(stage, "diffusion_config"), _config_value(stage, "engine_args")):
            value = _config_value(source, name)
            if value is not None:
                return value
        return None

    if not option("streaming_output") or not option("step_execution"):
        return None
    model_config = option("model_config")
    variant = _config_value(model_config, "model_variant") if model_config is not None else None
    if not isinstance(variant, str) or "-" not in variant:
        return None
    task = variant.split("-", 1)[0]
    if task not in ("avatar", "editing"):
        return None
    return ViduS3UnitSpec(task=cast(Literal["avatar", "editing"], task), variant=variant)


def _decode_base64_bytes(raw: str, *, field_name: str) -> bytes:
    payload = raw.split(",", 1)[1] if raw.startswith("data:") and "," in raw else raw
    try:
        decoded = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 payload for {field_name}") from exc
    if not decoded:
        raise ValueError(f"{field_name} must not be empty")
    return decoded


def _pil_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def _decode_single_reference_bytes(
    item: object,
    *,
    resolve_local_path: Callable[[object], str] | None,
) -> bytes:
    if isinstance(item, bytes):
        if not item:
            raise ValueError("Reference image bytes must not be empty")
        return item
    if isinstance(item, Image.Image):
        return _pil_to_png_bytes(item)
    if isinstance(item, UrlImageReference):
        item = item.image_url
    elif isinstance(item, FileImageReference):
        raise ValueError("file_id image references are not supported for Vidu S3 unit streams")
    elif isinstance(item, Mapping):
        if "image_url" in item:
            item = item["image_url"]
        elif "url" in item:
            item = item["url"]
        else:
            raise ValueError("Reference image object must contain 'image_url'")
    if not isinstance(item, str) or not item.strip():
        raise ValueError("Reference image must be a data URL, base64 string, or local file path")
    value = item.strip()
    if value.startswith("data:"):
        if "," not in value:
            raise ValueError("Reference data URL is missing comma separator")
        return _decode_base64_bytes(value, field_name="image_reference")
    if value.startswith(("http://", "https://")):
        raise ValueError("HTTP(S) image URLs are not supported in unit mode; send a data URL or local path")
    if resolve_local_path is not None and (value.startswith("/") or Path(value).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}):
        resolved = resolve_local_path(value)
        try:
            data = Path(resolved).read_bytes()
        except OSError as exc:
            raise ValueError(f"Failed to read local reference image: {exc}") from exc
        if not data:
            raise ValueError("Local reference image file is empty")
        return data
    return _decode_base64_bytes(value, field_name="image_reference")


def decode_reference_images(
    raw_refs: object,
    *,
    task: Literal["avatar", "editing"],
    resolve_local_path: Callable[[object], str] | None = None,
) -> list[bytes]:
    """Decode 1 (Avatar) or 1..2 (Editing) reference images into encoded image bytes."""
    if raw_refs is None:
        return []
    items = list(raw_refs) if isinstance(raw_refs, (list, tuple)) else [raw_refs]
    if not items:
        raise ValueError("image_reference must not be empty")
    max_refs = 1 if task == "avatar" else EDITING_MAX_REFERENCE_IMAGES
    if len(items) > max_refs:
        what = "1 portrait image" if task == "avatar" else f"at most {max_refs} reference images"
        raise ValueError(f"Vidu S3 {task} requires {what}")
    return [_decode_single_reference_bytes(item, resolve_local_path=resolve_local_path) for item in items]


class _AudioUnitBuffer:
    """Buffers mono 48 kHz PCM into exact 0.5 s float32 units."""

    def __init__(self) -> None:
        self._buf = bytearray()

    @property
    def buffered_bytes(self) -> int:
        return len(self._buf)

    def append(
        self,
        raw: bytes,
        *,
        audio_format: str = "pcm_f32le",
        sample_rate_hz: int = AUDIO_SAMPLE_RATE,
        flush: bool = False,
    ) -> list[np.ndarray]:
        if sample_rate_hz != AUDIO_SAMPLE_RATE:
            raise ValueError(f"Vidu S3 Avatar requires {AUDIO_SAMPLE_RATE} Hz mono audio, got {sample_rate_hz}")
        fmt = audio_format.lower()
        if fmt in ("pcm_f32le", "f32le"):
            if len(raw) % 4 != 0:
                raise ValueError("pcm_f32le payload byte length must be a multiple of 4")
            pcm_f32 = raw
        elif fmt in ("pcm16", "pcm_s16le", "s16le"):
            if len(raw) % 2 != 0:
                raise ValueError("pcm16 payload byte length must be a multiple of 2")
            samples = np.frombuffer(raw, dtype="<i2").astype("<f4") / 32768.0
            pcm_f32 = samples.tobytes()
        else:
            raise ValueError(f"Unsupported audio format {audio_format!r}; expected 'pcm_f32le' or 'pcm16'")

        if len(self._buf) + len(pcm_f32) > _MAX_PENDING_AUDIO_BYTES:
            raise ValueError("Avatar audio input buffer is full")
        self._buf.extend(pcm_f32)

        units: list[np.ndarray] = []
        while len(self._buf) >= _AUDIO_UNIT_BYTES:
            chunk = bytes(self._buf[:_AUDIO_UNIT_BYTES])
            del self._buf[:_AUDIO_UNIT_BYTES]
            arr = np.frombuffer(chunk, dtype="<f4").copy()
            if not np.isfinite(arr).all():
                raise ValueError("Avatar audio unit contains non-finite samples")
            units.append(arr)

        if flush and self._buf:
            tail = bytes(self._buf)
            self._buf.clear()
            padded = tail + b"\x00" * (_AUDIO_UNIT_BYTES - len(tail))
            arr = np.frombuffer(padded, dtype="<f4").copy()
            if not np.isfinite(arr).all():
                raise ValueError("Avatar audio unit contains non-finite samples")
            units.append(arr)
        return units

    def clear(self) -> int:
        discarded = len(self._buf)
        self._buf.clear()
        return discarded


class _VideoUnitBuffer:
    """Buffers Editing camera frames into a 1-frame head unit, then 4-frame units."""

    def __init__(self) -> None:
        self._frames: list[bytes] = []
        self._unit_frames = EDITING_FIRST_UNIT_FRAMES
        self._pending_switch_revision: int | None = None

    @property
    def buffered_bytes(self) -> int:
        return sum(len(frame) for frame in self._frames)

    @property
    def buffered_frames(self) -> int:
        return len(self._frames)

    def append(self, frames: list[bytes], *, flush: bool = False) -> list[tuple[list[bytes], int | None]]:
        if len(self._frames) + len(frames) > _MAX_PENDING_VIDEO_FRAMES:
            raise ValueError("Editing video frame buffer is full")
        self._frames.extend(frames)
        emitted: list[tuple[list[bytes], int | None]] = []
        while len(self._frames) >= self._unit_frames:
            size = self._unit_frames
            taken = self._frames[:size]
            del self._frames[:size]
            switch_rev = self._pending_switch_revision
            self._pending_switch_revision = None
            self._unit_frames = EDITING_UNIT_FRAMES
            emitted.append((taken, switch_rev))
        if flush and self._frames:
            size = self._unit_frames
            taken = list(self._frames)
            self._frames.clear()
            taken.extend([taken[-1]] * (size - len(taken)))
            switch_rev = self._pending_switch_revision
            self._pending_switch_revision = None
            self._unit_frames = EDITING_UNIT_FRAMES
            emitted.append((taken, switch_rev))
        return emitted

    def switch(self, revision: int) -> tuple[list[bytes], int] | None:
        """Arm a 1-frame scene switch; immediately consume 1 buffered frame if available."""
        self._unit_frames = EDITING_FIRST_UNIT_FRAMES
        self._pending_switch_revision = revision
        if self._frames:
            frame = self._frames.pop(0)
            self._pending_switch_revision = None
            self._unit_frames = EDITING_UNIT_FRAMES
            return [frame], revision
        return None

    def cancel_switch(self, *, opened: bool) -> None:
        self._pending_switch_revision = None
        if opened:
            self._unit_frames = EDITING_UNIT_FRAMES

    def clear(self) -> int:
        discarded = self.buffered_bytes
        self._frames.clear()
        return discarded


class ViduS3UnitIngress:
    """Session-scoped coordinator for unit-streamed Vidu S3 on ``/v1/realtime/video``."""

    def __init__(
        self,
        spec: ViduS3UnitSpec,
        *,
        request_id: str,
        prompt: str,
        reference_bytes: list[bytes],
    ) -> None:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Vidu S3 unit mode requires a non-empty prompt")
        if not reference_bytes:
            what = "portrait" if spec.task == "avatar" else "reference image"
            raise ValueError(f"Vidu S3 {spec.task} unit mode requires a {what} in session.start")
        self.spec = spec
        self.request_id = request_id
        self.prompt = prompt
        self.reference_bytes = reference_bytes
        self.revision = 0
        self.preparing_revision: int | None = None
        self.opened = False
        self.bootstrap_ready = asyncio.Event()
        self.engine_ready = asyncio.Event()
        self._audio_buf = _AudioUnitBuffer()
        self._video_buf = _VideoUnitBuffer()
        self._opening_unit: dict[str, Any] | None = None
        self._event_seq = 0

        if spec.task == "avatar":
            # Avatar opens immediately with a portrait prefill head; speech units follow as interactions.
            self._opening_unit = {
                "prepare": prompt,
                "revision": 0,
                UNIT_REFERENCES_KEY: list(reference_bytes),
            }
            self.opened = True
            self.bootstrap_ready.set()

    @classmethod
    def from_start_request(
        cls,
        spec: ViduS3UnitSpec,
        *,
        request_id: str,
        request: VideoGenerationRequest,
        resolve_local_path: Callable[[object], str] | None = None,
    ) -> ViduS3UnitIngress:
        extra = request.extra_params or {}
        raw_refs: object = request.image_reference
        if raw_refs is None:
            if "reference_image_paths" in extra:
                raw_refs = extra["reference_image_paths"]
            elif "image_path" in extra:
                raw_refs = extra["image_path"]
        ref_bytes = decode_reference_images(raw_refs, task=spec.task, resolve_local_path=resolve_local_path)
        return cls(spec, request_id=request_id, prompt=request.prompt, reference_bytes=ref_bytes)

    def validate_start(
        self,
        *,
        num_frames: int | None,
        fps: int | float | None,
        streaming_buffer_seconds: float | None,
    ) -> str | None:
        if streaming_buffer_seconds is not None or num_frames is not None:
            return "Vidu S3 unit sessions are input-driven and do not accept num_frames or streaming_buffer_seconds"
        if fps not in (None, VIDEO_FPS):
            return f"Vidu S3 unit sessions run at {VIDEO_FPS} FPS"
        return None

    def start_metadata(self) -> dict[str, Any]:
        return {
            "task": self.spec.task,
            "variant": self.spec.variant,
            "stream_mode": "unit",
            "fps": VIDEO_FPS,
            "audio_sample_rate": AUDIO_SAMPLE_RATE,
            "avatar_chunk_samples": AVATAR_CHUNK_SAMPLES,
            "editing_first_unit_frames": EDITING_FIRST_UNIT_FRAMES,
            "editing_unit_frames": EDITING_UNIT_FRAMES,
        }

    def opening_media(self) -> dict[str, Any]:
        if self._opening_unit is None:
            raise RuntimeError("Vidu S3 unit opening payload is not ready")
        unit = self._opening_unit
        self._opening_unit = None
        return {UNIT_KEY: unit}

    async def wait_for_bootstrap(self, stop: asyncio.Event, timeout: float) -> None:
        if self.bootstrap_ready.is_set():
            return
        ready = asyncio.create_task(self.bootstrap_ready.wait())
        stopped = asyncio.create_task(stop.wait())
        try:
            await asyncio.wait({ready, stopped}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            if stop.is_set():
                raise RuntimeError("Vidu S3 unit session stopped during bootstrap")
            if not self.bootstrap_ready.is_set():
                raise TimeoutError("Timed out waiting for the opening Vidu S3 camera frame")
        finally:
            for task in (ready, stopped):
                task.cancel()
            await asyncio.gather(ready, stopped, return_exceptions=True)

    def _next_event_id(self, prefix: str, client_event_id: object = None) -> str:
        self._event_seq += 1
        if isinstance(client_event_id, str) and client_event_id.strip():
            return client_event_id.strip()
        return f"vidu-{prefix}-{self._event_seq}"

    def _wrap_unit_interaction(self, unit: dict[str, Any], *, event_id: str) -> OmniInteractionPrompt:
        return {
            "event_id": event_id,
            "event": cast(OmniInteractionEvent, {"multi_modal_data": {UNIT_KEY: unit}}),
        }

    def receive_append(
        self,
        msg: Mapping[str, Any],
        *,
        binary_payload: bytes | None = None,
    ) -> tuple[list[OmniInteractionPrompt], dict[str, Any]]:
        """Accept one ``session.unit.append`` frame and return ready engine interactions + ack."""
        flush = bool(msg.get("flush", False))
        client_event_id = msg.get("event_id")

        if self.spec.task == "avatar":
            if msg.get("video_frames") is not None:
                raise ValueError("Vidu S3 Avatar unit mode accepts audio only, not video_frames")
            if binary_payload is not None:
                raw = binary_payload
            else:
                audio_b64 = msg.get("audio")
                if audio_b64 is None:
                    if not flush:
                        raise ValueError("session.unit.append requires 'audio' (base64) or binary payload for Avatar")
                    raw = b""
                elif not isinstance(audio_b64, str):
                    raise ValueError("'audio' must be a base64 string")
                else:
                    raw = _decode_base64_bytes(audio_b64, field_name="audio") if audio_b64 else b""
            audio_format = msg.get("format", "pcm_f32le")
            sample_rate_hz = msg.get("sample_rate_hz", AUDIO_SAMPLE_RATE)
            if not isinstance(audio_format, str):
                raise ValueError("'format' must be a string")
            if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int):
                raise ValueError("'sample_rate_hz' must be an integer")
            chunks = self._audio_buf.append(
                raw, audio_format=audio_format, sample_rate_hz=sample_rate_hz, flush=flush
            )
            interactions = [
                self._wrap_unit_interaction(
                    {UNIT_AUDIO_KEY: chunk},
                    event_id=self._next_event_id("audio", client_event_id if idx == 0 else None),
                )
                for idx, chunk in enumerate(chunks)
            ]
            ack = {
                "type": "session.unit.queued",
                "request_id": self.request_id,
                **({"event_id": client_event_id} if isinstance(client_event_id, str) and client_event_id else {}),
                "units_queued": len(interactions),
                "buffered_bytes": self._audio_buf.buffered_bytes,
            }
            return interactions, ack

        # Editing task: video frames only.
        if msg.get("audio") or binary_payload is not None:
            raise ValueError("Vidu S3 Editing unit mode accepts video_frames only, not audio")
        raw_frames = msg.get("video_frames")
        decoded_frames: list[bytes] = []
        if raw_frames is None:
            if not flush:
                raise ValueError("session.unit.append requires 'video_frames' for Editing")
        else:
            if not isinstance(raw_frames, list) or not raw_frames or not all(isinstance(f, str) for f in raw_frames):
                raise ValueError("'video_frames' must be a non-empty list of base64 image strings")
            decoded_frames = [_decode_base64_bytes(frame, field_name="video_frames") for frame in raw_frames]

        emitted = self._video_buf.append(decoded_frames, flush=flush)
        interactions = []
        queued_count = 0
        for idx, (frame_group, switch_rev) in enumerate(emitted):
            if not self.opened:
                self._opening_unit = {
                    UNIT_VIDEO_FRAMES_KEY: frame_group,
                    UNIT_REFERENCES_KEY: list(self.reference_bytes),
                }
                self.opened = True
                self.bootstrap_ready.set()
                queued_count += 1
                continue
            unit: dict[str, Any] = {UNIT_VIDEO_FRAMES_KEY: frame_group}
            if switch_rev is not None:
                unit["switch_revision"] = switch_rev
            interactions.append(
                self._wrap_unit_interaction(
                    unit,
                    event_id=self._next_event_id("video", client_event_id if idx == 0 else None),
                )
            )
            queued_count += 1
        ack = {
            "type": "session.unit.queued",
            "request_id": self.request_id,
            **({"event_id": client_event_id} if isinstance(client_event_id, str) and client_event_id else {}),
            "units_queued": queued_count,
            "buffered_frames": self._video_buf.buffered_frames,
            "buffered_bytes": self._video_buf.buffered_bytes,
        }
        return interactions, ack

    def receive_condition_update(
        self,
        msg: Mapping[str, Any],
        *,
        force_reset_kv: bool = False,
        resolve_local_path: Callable[[object], str] | None = None,
    ) -> tuple[OmniInteractionPrompt | None, dict[str, Any]]:
        """Accept ``session.condition.update``, ``session.kv.reset``, or prompt interaction."""
        client_event_id = msg.get("event_id")
        raw_prompt = msg.get("prompt")
        if raw_prompt is None:
            next_prompt = self.prompt
        elif isinstance(raw_prompt, str) and raw_prompt.strip():
            next_prompt = raw_prompt
        else:
            raise ValueError("'prompt' must be a non-empty string when provided")

        raw_refs: object = msg.get("image_reference")
        if raw_refs is None and "reference_image_paths" in msg:
            raw_refs = msg["reference_image_paths"]
        elif raw_refs is None and "image_path" in msg:
            raw_refs = msg["image_path"]
        new_refs = (
            decode_reference_images(raw_refs, task=self.spec.task, resolve_local_path=resolve_local_path)
            if raw_refs is not None
            else None
        )
        reset_kv = bool(msg.get("reset_kv", False)) or force_reset_kv
        if self.spec.task == "avatar" and new_refs is not None:
            # Changing the Avatar portrait mid-stream requires re-prefilling its KV sink.
            reset_kv = True

        self.prompt = next_prompt
        if new_refs is not None:
            self.reference_bytes = new_refs
        self.revision += 1

        if not self.opened:
            # Editing before the first camera frame: the opening unit will carry the updated state.
            ack = {
                "type": "session.condition.queued",
                "request_id": self.request_id,
                **({"event_id": client_event_id} if isinstance(client_event_id, str) and client_event_id else {}),
                "revision": self.revision,
                "reset_kv": reset_kv,
                "ready": True,
            }
            return None, ack

        unit: dict[str, Any] = {"prepare": next_prompt, "revision": self.revision}
        if new_refs is not None:
            unit[UNIT_REFERENCES_KEY] = list(new_refs)
        if self.spec.task == "avatar" and reset_kv:
            unit["reset_kv"] = True
        if self.spec.task == "editing":
            self.preparing_revision = self.revision
            self._video_buf.cancel_switch(opened=True)

        interaction = self._wrap_unit_interaction(
            unit,
            event_id=self._next_event_id("cond", client_event_id),
        )
        ack = {
            "type": "session.condition.queued",
            "request_id": self.request_id,
            **({"event_id": client_event_id} if isinstance(client_event_id, str) and client_event_id else {}),
            "revision": self.revision,
            "reset_kv": reset_kv,
        }
        return interaction, ack

    def receive_clear(self, msg: Mapping[str, Any]) -> dict[str, Any]:
        """Discard uncommitted buffered audio or video frames while retaining model KV."""
        client_event_id = msg.get("event_id")
        discarded = self._audio_buf.clear() if self.spec.task == "avatar" else self._video_buf.clear()
        return {
            "type": "session.unit.cleared",
            "request_id": self.request_id,
            **({"event_id": client_event_id} if isinstance(client_event_id, str) and client_event_id else {}),
            "discarded_bytes": discarded,
        }

    def on_condition_result(self, condition: Mapping[str, Any]) -> tuple[OmniInteractionPrompt | None, dict[str, Any]]:
        """Process a ``UNIT_CONDITION_KEY`` control output from the Vidu S3 pipeline."""
        revision = condition.get("revision")
        ready = bool(condition.get("ready", False))
        kv_reset = bool(condition.get("kv_reset", False))
        event: dict[str, Any] = {
            "type": "session.condition.ready",
            "request_id": self.request_id,
            "revision": revision,
            "ready": ready,
            **({"kv_reset": True} if kv_reset else {}),
        }
        immediate_interaction: OmniInteractionPrompt | None = None
        if self.spec.task == "editing" and revision == self.preparing_revision:
            self.preparing_revision = None
            if ready and isinstance(revision, int):
                switched = self._video_buf.switch(revision)
                if switched is not None:
                    frame_group, switch_rev = switched
                    immediate_interaction = self._wrap_unit_interaction(
                        {UNIT_VIDEO_FRAMES_KEY: frame_group, "switch_revision": switch_rev},
                        event_id=self._next_event_id("switch"),
                    )
        return immediate_interaction, event


__all__ = [
    "ViduS3UnitIngress",
    "ViduS3UnitSpec",
    "decode_reference_images",
    "live_vidu_s3_unit_spec",
]
