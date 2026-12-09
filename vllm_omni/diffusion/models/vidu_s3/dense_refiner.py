# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Vidu S3 (transformer/models/dense_refiner.py).
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from .kernels.rope import (
    RotaryPhases,
    apply_rotary,
    temporal_rotary,
    video_rotary,
)
from .layers import GatedMLP, Int8Linear, RMSNorm, TimestepEmbedding
from .utils import (
    ViduS3AvatarRefinerRequest,
    ViduS3EditingRefinerRequest,
    gather_sequence,
    heads_to_sequence,
    heads_to_sequence_async,
    sequence_counts,
    sequence_to_heads,
    sequence_to_heads_async,
    split_sequence,
)
from .weights import load_weights, resolve_checkpoint

Positions = tuple[Tensor | int, RotaryPhases, RotaryPhases | None]


class ViduS3DenseRefiner(nn.Module):
    """A learned 2x upscaler followed by one t=0.5 refinement step."""

    ALLOWED_GEMM_BACKENDS = frozenset({"int8", "bf16"})
    DEFAULT_GEMM_BACKEND = "int8"

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        subfolder: str | None = None,
        device: str | int | torch.device | None = None,
        dtype: str | torch.dtype = "bf16",
        gemm_backend: str | None = None,
        task: str = "avatar",
        cp_group: dist.ProcessGroup | None = None,
        tp_group=None,
    ) -> None:
        super().__init__()
        if task not in ("avatar", "editing"):
            raise ValueError(f"Unknown task: {task!r}")
        gemm_backend = self.DEFAULT_GEMM_BACKEND if gemm_backend is None else gemm_backend
        if gemm_backend not in self.ALLOWED_GEMM_BACKENDS:
            raise ValueError(f"Refiner gemm_backend must be 'int8' or 'bf16', got {gemm_backend!r}")
        if dtype != torch.bfloat16 and not (isinstance(dtype, str) and dtype.lower() == "bf16"):
            raise ValueError("Refiner requires BF16 activations")
        if device is None:
            device = "cuda"
        self.device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Refiner requires a CUDA device")
        self.task, self.gemm_backend, self.dtype = task, gemm_backend, torch.bfloat16
        self.cp_group = cp_group

        if path is None:
            raise ValueError("Refiner requires a checkpoint path")
        config, self.path = resolve_checkpoint(path, subfolder)
        hidden, heads = config["hidden_size"], config["num_attention_heads"]
        depth, ffn = config["num_layers"], config["ffn_hidden_size"]
        avatar = task == "avatar"
        channels = config["video_channels"]
        dac_channels = config["dac_channels"] if avatar else 0
        if heads <= 0 or hidden <= 0 or hidden % (16 * heads) or depth <= 0:
            raise ValueError("The network needs positive depth and a head dimension divisible by 16")
        self.num_heads = heads
        cp_size = dist.get_world_size(cp_group) if cp_group is not None else 1
        if heads % cp_size:
            raise ValueError("Attention heads must be divisible by the CP group size")
        if cp_size == 1:
            self.cp_group = cp_group = None
        elif dist.get_backend(cp_group) != dist.Backend.NCCL:
            raise ValueError("Refiner requires an NCCL CP group")
        self.rope_interpolate_factor = config["rope_interpolate_factor"] if avatar else 1.0
        if not math.isfinite(self.rope_interpolate_factor) or self.rope_interpolate_factor <= 0:
            raise ValueError("rope_interpolate_factor must be positive and finite")
        with torch.device("meta"):
            self.patch_embed = nn.Sequential(
                nn.Linear(channels, hidden, dtype=torch.bfloat16), RMSNorm(hidden, dtype=torch.bfloat16)
            )
            self.a_embed = (
                nn.Sequential(
                    nn.Linear(dac_channels, hidden, dtype=torch.bfloat16),
                    RMSNorm(hidden, dtype=torch.bfloat16),
                )
                if avatar
                else None
            )
            self.timestep_embed = TimestepEmbedding(hidden, dtype=torch.bfloat16)
            self.vidu_blocks = nn.ModuleList(
                RefinerBlock(
                    hidden,
                    heads,
                    ffn,
                    avatar=avatar,
                    quantized=gemm_backend == "int8",
                    cp_group=cp_group,
                    tp_group=tp_group,
                )
                for _ in range(depth)
            )
            self.final_layer = FinalLayer(hidden, channels)
            self.upscaler = LatentUpscaler(channels, config["upscaler_channels"], config["upscaler_blocks"]).float()
        load_weights(self, self.path)
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            embeddings = tuple(
                self.timestep_embed(torch.tensor([time], dtype=self.dtype, device="cpu")) for time in (0.0, 0.5)
            )
            for block in self.vidu_blocks:
                block.precompute_adaln(embeddings)
            self.final_layer.precompute_adaln(embeddings)
        self.timestep_embed = None
        # load_weights() assigns CPU tensors; AdaLN precompute runs on CPU on
        # purpose, then the finished module moves to its device as a whole.
        self.to(self.device).eval().requires_grad_(False)
        self.reset()

    @torch.inference_mode()
    def infer(self, request: ViduS3AvatarRefinerRequest | ViduS3EditingRefinerRequest) -> Tensor:
        avatar = self.task == "avatar"
        video = request.video_latent
        channels = self.patch_embed[0].in_features
        if video.ndim != 5 or video.shape[:2] != (1, channels):
            raise ValueError(f"video_latent must have shape [1,{channels},T,h,w]")
        frames, height, width = video.shape[2:]
        previous = self.previous_lr
        first = previous is None
        start, seed = request.latent_start, request.seed
        if start != self.next_start:
            raise ValueError(f"Expected latent_start={self.next_start}, got {start!r}")
        if avatar:
            body = frames - int(first)
            if not 1 <= body <= 3:
                raise ValueError(
                    "Avatar needs an LR head plus 1–3 body frames on its first call; later calls take 1–3 body frames"
                )
        elif frames != 1:
            raise ValueError("Editing requires one LR frame per call")
        reference = request.reference_latent
        prefix = int(avatar or not first)
        if prefix:
            shape = (1, channels, 1, 2 * height, 2 * width)
            if reference is None or reference.shape != shape:
                raise ValueError(f"{self.task} refiner requires an HR reference_latent shaped {shape}")
        elif reference is not None:
            raise ValueError("The first Editing chunk must have reference_latent=None")
        dac = audio = None
        if avatar:
            dac = request.audio_ref
            count, dac_channels = round(25 * body / 3), self.a_embed[0].in_features
            if dac is None or dac.shape != (1, dac_channels, count):
                raise ValueError(f"Avatar requires DAC audio_ref shaped [1,{dac_channels},{count}]")
            dac = dac.to(self.device, self.dtype)
            audio = dac if self.dac_tail is None else torch.cat((self.dac_tail, dac), dim=-1)

        video = video.to(self.device, torch.float32)
        window = video if first else torch.cat((previous, video), dim=2)
        first_new = start + int(avatar and first)
        with torch.autocast(self.device.type, enabled=False):
            state = self.upscaler(window)
            if reference is not None:
                state[:, :, :1] = reference.to(self.device, torch.float32)
            new = state[:, :, prefix:]
            for offset in range(new.shape[2]):
                # Keep the existing per-frame seed convention independent of chunk boundaries.
                key = f"astra-windowed-refiner-v1:{seed}:{first_new + offset}".encode("ascii")
                noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little") % 2**63
                generator = torch.Generator(device=self.device).manual_seed(noise_seed)
                frame = new[0, :, offset]
                noise = torch.randn(
                    frame.shape,
                    generator=generator,
                    device=self.device,
                    dtype=torch.float32,
                )
                frame.copy_(0.5 * frame + 0.5 * noise)
            velocity = self.forward_with_positions(state, audio, self.prepare_positions(state, audio))
            new.sub_(0.5 * velocity[:, :, prefix:])
        self.previous_lr = video[:, :, -1:].clone()
        self.dac_tail = None if dac is None else dac[..., -2:].clone()
        self.next_start = start + frames
        return state if avatar and first else new

    def prepare_positions(self, state: Tensor, audio_ref: Tensor | None) -> Positions:
        _, _, frames, height, width = state.shape
        avatar = self.task == "avatar"
        head_dim = self.patch_embed[0].out_features // self.num_heads
        video_rope = video_rotary(((frames, height, width),), 0, head_dim, state.device, mode="exp")
        if not avatar:
            counts = sequence_counts(frames * height * width, self.cp_group)
            rank = dist.get_rank(self.cp_group) if self.cp_group is not None else 0
            start = sum(counts[:rank])
            boundary = (frames - 1) * height * width
            if start >= boundary or start + counts[rank] <= boundary:
                return int(start >= boundary), video_rope, None
        selector = torch.arange(frames, device=state.device) >= (1 if avatar else frames - 1)
        selector = selector.repeat_interleave(height * width).long()
        selector = split_sequence(selector, self.cp_group)
        audio_rope = None
        if avatar:
            audio_rope = temporal_rotary(
                0,
                audio_ref.shape[-1],
                head_dim // 4,
                state.device,
                mode="exp",
                interpolation=self.rope_interpolate_factor,
            )
        return selector, video_rope, audio_rope

    def forward_with_positions(self, state: Tensor, audio_ref: Tensor | None, positions: Positions) -> Tensor:
        batch, _, frames, height, width = state.shape
        selector, video_rope, audio_rope = positions
        video = state.permute(2, 3, 4, 0, 1).flatten(0, 2).to(self.dtype)
        video = self.patch_embed(split_sequence(video, self.cp_group).transpose(0, 1))
        audio = None
        if self.task == "avatar":
            audio = audio_ref.permute(2, 0, 1).to(self.dtype)
            audio = self.a_embed(split_sequence(audio, self.cp_group).transpose(0, 1))
        for block in self.vidu_blocks:
            video, audio = block(video, audio, selector, video_rope, audio_rope)
        velocity = self.final_layer(video, selector).transpose(0, 1)
        velocity = gather_sequence(
            velocity,
            sequence_counts(frames * height * width, self.cp_group),
            self.cp_group,
        )
        return velocity.reshape(frames, height, width, batch, -1).permute(3, 4, 0, 1, 2).float()

    def reset(self) -> None:
        self.previous_lr = self.dac_tail = None
        self.next_start = 0


def refiner_affine(x, scale, residual=None, *, selector=None):
    values = x.float()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
    delta = (normalized * (scale if selector is None else scale[selector])).to(x.dtype)
    return delta if residual is None else residual + delta


class RefinerAttention(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        *,
        avatar: bool,
        quantized: bool,
        cp_group=None,
    ):
        super().__init__()
        self.cp_group = cp_group
        self.heads, self.head_dim = heads, hidden // heads
        linear = Int8Linear if quantized else nn.Linear
        self.x_qkv = linear(hidden, 3 * hidden, bias=False, dtype=torch.bfloat16)
        self.x_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.q_layernorm, self.k_layernorm = (
            RMSNorm(self.head_dim, dtype=torch.bfloat16),
            RMSNorm(self.head_dim, dtype=torch.bfloat16),
        )
        if avatar:
            self.a_qkv = linear(hidden, 3 * hidden, bias=False, dtype=torch.bfloat16)
            self.a_proj = linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
            self.a_q_layernorm, self.a_k_layernorm = (
                RMSNorm(self.head_dim, dtype=torch.bfloat16),
                RMSNorm(self.head_dim, dtype=torch.bfloat16),
            )

    def _project_qkv_local(self, value: Tensor, projection: Int8Linear | nn.Linear) -> Tensor:
        return projection(value).unflatten(-1, (self.heads, 3, self.head_dim)).permute(1, 2, 0, 3, 4)

    def project_qkv(self, value: Tensor, projection: Int8Linear | nn.Linear, counts: tuple[int, ...]) -> Tensor:
        qkv = self._project_qkv_local(value, projection)
        return sequence_to_heads(qkv, counts, self.cp_group)

    def project_output(self, value: Tensor, projection: Int8Linear | nn.Linear, counts: tuple[int, ...]) -> Tensor:
        local = heads_to_sequence(value, counts, self.cp_group)
        return projection(local.permute(2, 0, 1, 3).flatten(2))

    @staticmethod
    def _split_head_weights(tensor: Tensor, cp_size: int, half_h: int) -> tuple[Tensor, Tensor]:
        """Split [cp_size * 2 * half_h * row_unit, ...] into Group A / Group B contiguous halves."""
        row_unit = tensor.shape[0] // (cp_size * 2 * half_h)
        tail = tensor.shape[1:]
        view = tensor.view(cp_size, 2, half_h * row_unit, *tail)
        a = view[:, 0].reshape(cp_size * half_h * row_unit, *tail).contiguous()
        b = view[:, 1].reshape(cp_size * half_h * row_unit, *tail).contiguous()
        return a, b

    @staticmethod
    def _merge_head_halves(local_a: Tensor, local_b: Tensor, cp_size: int) -> Tensor:
        """Interleave Group A / Group B head outputs back into canonical [local_tokens, heads, B, head_dim]."""
        local_tokens = local_a.shape[0]
        half_h = local_a.shape[1] // cp_size
        tail = local_a.shape[2:]
        a = local_a.view(local_tokens, cp_size, half_h, *tail)
        b = local_b.view(local_tokens, cp_size, half_h, *tail)
        return torch.cat((a, b), dim=2).flatten(1, 2)

    def _get_head_split_qkv(self, cp_size: int, half_h: int):
        cache = getattr(self, "_head_split_qkv_cache", None)
        if cache is not None and cache[0] == (cp_size, half_h) and cache[1] is self.x_qkv.weight:
            return cache[2]
        w_a, w_b = self._split_head_weights(self.x_qkv.weight, cp_size, half_h)
        if isinstance(self.x_qkv, Int8Linear):
            s_a, s_b = self._split_head_weights(self.x_qkv.weight_scale, cp_size, half_h)
            entry = (w_a, s_a, w_b, s_b)
        else:
            entry = (w_a, None, w_b, None)
        self._head_split_qkv_cache = ((cp_size, half_h), self.x_qkv.weight, entry)
        return entry

    def _forward_head_split(
        self,
        video: Tensor,
        audio: Tensor | None,
        video_counts: tuple[int, ...],
        video_rope,
        audio_rope,
        cp_size: int,
    ) -> tuple[Tensor, Tensor | None]:
        """2-chunk head-split USP pipeline: zero weight re-reads and overlaps All-to-All with SDPA."""
        local_heads = self.heads // cp_size
        half_h = local_heads // 2
        half_total_heads = cp_size * half_h
        w_a, s_a, w_b, s_b = self._get_head_split_qkv(cp_size, half_h)

        # Quantize video once and run Group A QKV (0.5x weights), then overlap
        # Group A All-to-All with Group B QKV (0.5x weights) + audio QKV.
        if isinstance(self.x_qkv, Int8Linear):
            from .kernels.gemm import int8_linear_prequantized, int8_quantize

            group_size = video.shape[-1] // self.x_qkv.weight_scale.shape[1]
            q_act, q_scales = int8_quantize(video, group_size)
            raw_a = int8_linear_prequantized(q_act, q_scales, w_a, s_a, video.shape[:-1], video.dtype)
        else:
            raw_a = F.linear(video, w_a)
        qkv_a_local = raw_a.unflatten(-1, (half_total_heads, 3, self.head_dim)).permute(1, 2, 0, 3, 4)
        h_in_a = sequence_to_heads_async(qkv_a_local, video_counts, self.cp_group)

        if isinstance(self.x_qkv, Int8Linear):
            raw_b = int8_linear_prequantized(q_act, q_scales, w_b, s_b, video.shape[:-1], video.dtype)
        else:
            raw_b = F.linear(video, w_b)
        qkv_b_local = raw_b.unflatten(-1, (half_total_heads, 3, self.head_dim)).permute(1, 2, 0, 3, 4)

        audio_counts = None
        h_in_audio = None
        if audio is not None:
            audio_counts = sequence_counts(audio_rope.cos.shape[0], self.cp_group)
            aqkv_local = self._project_qkv_local(audio, self.a_qkv)
            # Queue tiny audio All-to-All before Group B so Group A SDPA can consume it immediately.
            h_in_audio = sequence_to_heads_async(aqkv_local, audio_counts, self.cp_group)
        h_in_b = sequence_to_heads_async(qkv_b_local, video_counts, self.cp_group)

        # Group A: QK-Norm + RoPE + SDPA runs while comm_stream transfers Group B QKV (h_in_b).
        qa, ka, va = h_in_a.wait().permute(2, 1, 0, 3, 4).unbind(-2)
        qa = apply_rotary(self.q_layernorm(qa.float()), video_rope, output_dtype=qa.dtype)
        ka = apply_rotary(self.k_layernorm(ka.float()), video_rope, output_dtype=ka.dtype)

        aq = ak = av = None
        if h_in_audio is not None:
            aq, ak, av = h_in_audio.wait().permute(2, 1, 0, 3, 4).unbind(-2)
            aq = apply_rotary(self.a_q_layernorm(aq.float()), audio_rope, output_dtype=aq.dtype)
            ak = apply_rotary(self.a_k_layernorm(ak.float()), audio_rope, output_dtype=ak.dtype)
            qa = torch.cat((qa, aq[:, :half_h]), dim=2)
            ka = torch.cat((ka, ak[:, :half_h]), dim=2)
            va = torch.cat((va, av[:, :half_h]), dim=2)

        out_a = F.scaled_dot_product_attention(qa, ka, va).permute(2, 1, 0, 3)
        del qa, ka, va
        if audio is None:
            h_out_a = heads_to_sequence_async(out_a, video_counts, self.cp_group)
            h_out_audio_a = None
        else:
            x_out_a, a_out_a = out_a.split((sum(video_counts), sum(audio_counts)))
            h_out_a = heads_to_sequence_async(x_out_a, video_counts, self.cp_group)
            h_out_audio_a = heads_to_sequence_async(a_out_a, audio_counts, self.cp_group)
        del out_a

        # Group B: QK-Norm + RoPE + SDPA runs while comm_stream transfers Group A output (h_out_a).
        qb, kb, vb = h_in_b.wait().permute(2, 1, 0, 3, 4).unbind(-2)
        qb = apply_rotary(self.q_layernorm(qb.float()), video_rope, output_dtype=qb.dtype)
        kb = apply_rotary(self.k_layernorm(kb.float()), video_rope, output_dtype=kb.dtype)
        if aq is not None:
            qb = torch.cat((qb, aq[:, half_h:]), dim=2)
            kb = torch.cat((kb, ak[:, half_h:]), dim=2)
            vb = torch.cat((vb, av[:, half_h:]), dim=2)
            del aq, ak, av

        out_b = F.scaled_dot_product_attention(qb, kb, vb).permute(2, 1, 0, 3)
        del qb, kb, vb
        if audio is None:
            h_out_b = heads_to_sequence_async(out_b, video_counts, self.cp_group)
            h_out_audio_b = None
        else:
            x_out_b, a_out_b = out_b.split((sum(video_counts), sum(audio_counts)))
            h_out_b = heads_to_sequence_async(x_out_b, video_counts, self.cp_group)
            h_out_audio_b = heads_to_sequence_async(a_out_b, audio_counts, self.cp_group)
        del out_b

        local_video = self._merge_head_halves(h_out_a.wait(), h_out_b.wait(), cp_size)
        video_proj = self.x_proj(local_video.permute(2, 0, 1, 3).flatten(2))
        if h_out_audio_a is None:
            return video_proj, None
        local_audio = self._merge_head_halves(h_out_audio_a.wait(), h_out_audio_b.wait(), cp_size)
        audio_proj = self.a_proj(local_audio.permute(2, 0, 1, 3).flatten(2))
        return video_proj, audio_proj

    def forward(self, video: Tensor, audio: Tensor | None, video_rope, audio_rope):
        video_counts = sequence_counts(video_rope.cos.shape[0], self.cp_group)
        cp_size = len(video_counts)
        local_heads = self.heads // cp_size
        if self.cp_group is not None and cp_size > 1 and local_heads >= 2 and local_heads % 2 == 0 and video.is_cuda:
            return self._forward_head_split(video, audio, video_counts, video_rope, audio_rope, cp_size)

        qkv = self.project_qkv(video, self.x_qkv, video_counts)
        q, k, v = qkv.permute(2, 1, 0, 3, 4).unbind(-2)
        # Refiner keeps Q/K normalization and rotation in FP32 until this cast.
        q = apply_rotary(self.q_layernorm(q.float()), video_rope, output_dtype=q.dtype)
        k = apply_rotary(self.k_layernorm(k.float()), video_rope, output_dtype=k.dtype)
        if audio is not None:
            audio_counts = sequence_counts(audio_rope.cos.shape[0], self.cp_group)
            aqkv = self.project_qkv(audio, self.a_qkv, audio_counts)
            aq, ak, av = aqkv.permute(2, 1, 0, 3, 4).unbind(-2)
            aq = apply_rotary(self.a_q_layernorm(aq.float()), audio_rope, output_dtype=aq.dtype)
            ak = apply_rotary(self.a_k_layernorm(ak.float()), audio_rope, output_dtype=ak.dtype)
            q, k, v = (
                torch.cat((q, aq), dim=2),
                torch.cat((k, ak), dim=2),
                torch.cat((v, av), dim=2),
            )
        # q, k and v are [batch, heads, tokens, head_dim], the layout SDPA
        # attends over; the backbones transpose because they hold [batch,
        # tokens, heads, head_dim]. The result returns as [tokens, heads, batch, head_dim].
        out = F.scaled_dot_product_attention(q, k, v).permute(2, 1, 0, 3)
        if audio is None:
            return self.project_output(out, self.x_proj, video_counts), None
        x_out, a_out = out.split((sum(video_counts), sum(audio_counts)))
        return self.project_output(x_out, self.x_proj, video_counts), self.project_output(
            a_out, self.a_proj, audio_counts
        )


class RefinerAdaLN(nn.Module):
    """AdaLN with unshifted scales: the refiner adds one in FP32 when it precomputes them."""

    def __init__(self, hidden: int):
        super().__init__()
        self.modulate_proj = nn.Linear(hidden, 4 * hidden, dtype=torch.bfloat16)

    def forward(self, time: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        attn_scale, attn_gate, mlp_scale, mlp_gate = self.modulate_proj(F.silu(time)).chunk(4, dim=-1)
        return attn_scale, attn_gate.tanh(), mlp_scale, mlp_gate.tanh()


class RefinerBlock(nn.Module):
    def __init__(
        self,
        hidden: int,
        heads: int,
        ffn: int,
        *,
        avatar: bool,
        quantized: bool,
        cp_group=None,
        tp_group=None,
    ):
        super().__init__()
        self.self_attention = RefinerAttention(
            hidden,
            heads,
            avatar=avatar,
            quantized=quantized,
            cp_group=cp_group,
        )
        self.x_mlp = GatedMLP(hidden, ffn, quantized=quantized, dtype=torch.bfloat16, tp_group=tp_group)
        self.x_adamod = RefinerAdaLN(hidden)
        self.a_adamod = RefinerAdaLN(hidden) if avatar else None
        if avatar:
            self.a_mlp = GatedMLP(
                hidden,
                ffn,
                quantized=quantized,
                dtype=torch.bfloat16,
                tp_group=tp_group,
            )

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        # Keep tanh in BF16, then add one to the two scales in FP32, as the
        # refiner was trained. Adding it in BF16 rounds every scale to 1/128.
        values = torch.stack([torch.cat(self.x_adamod(time), dim=0).float() for time in embeddings])
        values[:, 0].add_(1)
        values[:, 2].add_(1)
        self.register_buffer("x_modulation", values, persistent=False)
        if self.a_adamod is not None:
            values = torch.cat(self.a_adamod(embeddings[0]), dim=0).float()
            values[0].add_(1)
            values[2].add_(1)
            self.register_buffer("a_modulation", values, persistent=False)
        self.x_adamod = self.a_adamod = None

    def forward(self, video, audio, selector: Tensor | int, video_rope, audio_rope):
        xs, xg, xms, xmg = self.x_modulation.unbind(1)
        if isinstance(selector, int):
            xs, xg, xms, xmg = xs[selector], xg[selector], xms[selector], xmg[selector]
            selector = None
        video_input = refiner_affine(video, xs, selector=selector)
        audio_input = None
        if audio is not None:
            audio_attn_scale, ag, ams, amg = self.a_modulation.unbind(0)
            audio_input = refiner_affine(audio, audio_attn_scale)
        vx, ax = self.self_attention(video_input, audio_input, video_rope, audio_rope)
        video = refiner_affine(vx, xg, video, selector=selector)
        video_input = refiner_affine(video, xms, selector=selector)
        video_update = self.x_mlp(video_input)
        video = refiner_affine(video_update, xmg, video, selector=selector)
        if audio is not None:
            audio = refiner_affine(ax, ag, audio)
            audio_input = refiner_affine(audio, ams)
            audio_update = self.a_mlp(audio_input)
            audio = refiner_affine(audio_update, amg, audio)
        return video, audio


class FinalLayer(nn.Module):
    def __init__(self, hidden: int, video_channels: int):
        super().__init__()
        self.linear = nn.Linear(hidden, video_channels, dtype=torch.bfloat16)
        self.adaln_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden, dtype=torch.bfloat16))
        self.norm = RMSNorm(hidden, affine=False, dtype=torch.bfloat16)

    def precompute_adaln(self, embeddings: tuple[Tensor, ...]) -> None:
        self.register_buffer(
            "scale",
            torch.cat([1 + self.adaln_modulation(time).float() for time in embeddings]),
            persistent=False,
        )
        self.adaln_modulation = None

    def forward(self, video: Tensor, selector: Tensor | int) -> Tensor:
        return self.linear((self.norm(video.float()) * self.scale[selector]).to(video.dtype))


class UpscaleBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(32, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(32, channels)

    def forward(self, x: Tensor) -> Tensor:
        hidden = F.silu(self.norm1(self.conv1(x)))
        return F.silu(x + self.norm2(self.conv2(hidden)))


class SpatialUpsampler(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, 4 * channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        return F.pixel_shuffle(self.conv(x), 2)


class LatentUpscaler(nn.Module):
    def __init__(self, in_channels: int, channels: int, blocks: int):
        super().__init__()
        self.initial_conv = nn.Conv3d(in_channels, channels, 3, padding=1)
        self.initial_norm = nn.GroupNorm(32, channels)
        self.res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.upsampler = SpatialUpsampler(channels)
        self.post_upsample_res_blocks = nn.ModuleList(UpscaleBlock(channels) for _ in range(blocks))
        self.final_conv = nn.Conv3d(channels, in_channels, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        batch, _, frames, _, _ = x.shape
        hidden = F.silu(self.initial_norm(self.initial_conv(x)))
        for block in self.res_blocks:
            hidden = block(hidden)
        hidden = self.upsampler(hidden.transpose(1, 2).flatten(0, 1))
        hidden = hidden.unflatten(0, (batch, frames)).transpose(1, 2)
        for block in self.post_upsample_res_blocks:
            hidden = block(hidden)
        skip = F.interpolate(
            x.transpose(1, 2).flatten(0, 1),
            size=hidden.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        return self.final_conv(hidden) + skip.unflatten(0, (batch, frames)).transpose(1, 2)
