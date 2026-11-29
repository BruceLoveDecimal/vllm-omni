# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SpecWM draft-and-verify chunks for LingBot World (arXiv:2611.26211).

A smaller LingBot World causal-fast transformer drafts each AR block with the
target's own initial noise and re-noise samples. The target runs once on the
draft's final-stage state; the relative L1 error between both clean latents
routes the block (see ``spec_decode.router``). The selected latent is committed
into both models' KV caches.

The pipeline is not modified: the speculator replaces its
``LingBotDMDBlockRunner`` with a subclass. Request mode and stepwise execution
both drive that runner through ``probe_step`` / ``apply_transition`` /
``commit_block_kv``, so both reach speculation through one seam.
"""

from __future__ import annotations

import dataclasses
import glob
import os
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import torch
from diffusers.utils.torch_utils import randn_tensor
from safetensors import safe_open
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.diffusion.attention.conditioning import ConditioningKVIdentity, ConditioningKVRepresentation
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig, get_sp_plan_from_model
from vllm_omni.diffusion.hooks.sequence_parallel import apply_sequence_parallel
from vllm_omni.diffusion.models.lingbot_world.dmd_block import ARBlockContext, LingBotDMDBlockRunner
from vllm_omni.diffusion.models.lingbot_world.pipeline import (
    LINGBOT_DMD_TIMESTEPS,
    LingBotWorldCausalDMDPipeline,
    _project_text_layer_kv,
)
from vllm_omni.diffusion.models.lingbot_world.transformer import (
    CameraModulationCache,
    CausalLingBotWorldTransformer3DModel,
    LingBotAttentionCache,
    LingBotTransformerCache,
)
from vllm_omni.experimental.ar_diffusion.capability import ARDiffusionKVCacheSpec
from vllm_omni.experimental.ar_diffusion.spec_decode.config import ARDiffusionSpeculativeConfig
from vllm_omni.experimental.ar_diffusion.spec_decode.router import ChunkDecision, SpeculativeChunkOps
from vllm_omni.experimental.ar_diffusion.spec_decode.speculator import BaseARDiffusionSpeculator
from vllm_omni.transformers_utils.repo_utils import hf_api

logger = init_logger(__name__)

_DRAFT_BRANCH = "main"
_DRAFT_TEXT_CACHE = "text"
_DRAFT_WEIGHT_PATTERNS = ["*.safetensors", "*.json"]


# ── draft checkpoint ──────────────────────────────────────────────────────


def _draft_weight_files(model: str) -> list[str]:
    """Safetensors files of a draft given as a local path or Hugging Face id.

    Both the original layout (shards at the repository root) and the
    Diffusers layout (``transformer/``) are accepted.
    """
    if os.path.isdir(model):
        root = model
    else:
        root = hf_api().snapshot_download(repo_id=model, allow_patterns=_DRAFT_WEIGHT_PATTERNS)
    transformer_dir = os.path.join(root, "transformer")
    if os.path.isdir(transformer_dir):
        root = transformer_dir
    files = sorted(glob.glob(os.path.join(root, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No safetensors weights found for the LingBot draft at {root}.")
    return files


def _checkpoint_shapes(files: list[str]) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                shapes[name] = tuple(handle.get_slice(name).get_shape())
    return shapes


def draft_transformer_kwargs(
    shapes: dict[str, tuple[int, ...]],
    target: CausalLingBotWorldTransformer3DModel,
) -> dict[str, object]:
    """Transformer arguments for the draft, from its weight shapes.

    The released 1.3B checkpoint ships no ``config.json``. Width, depth and
    FFN size come from the weights; patching, text width, frame block and
    attention window must match the target, because both models share the
    conditioning, the chunk geometry and the KV page layout.
    """
    target_config = target.config
    dim = shapes["blocks.0.self_attn.q.weight"][0]
    head_dim = int(target_config.attention_head_dim)
    if dim % head_dim:
        raise ValueError(f"LingBot draft width {dim} is not a multiple of the target head size {head_dim}.")
    block_indices = {int(name.split(".")[1]) for name in shapes if name.startswith("blocks.")}
    num_layers = max(block_indices) + 1
    if block_indices != set(range(num_layers)):
        raise ValueError("LingBot draft checkpoint has non-contiguous transformer blocks.")
    text_dim = shapes["text_embedding.0.weight"][1]
    in_channels = shapes["patch_embedding.weight"][1]
    if text_dim != int(target_config.text_dim):
        raise ValueError(f"LingBot draft text width {text_dim} differs from the target's {target_config.text_dim}.")
    if in_channels != int(target_config.in_channels):
        raise ValueError(
            f"LingBot draft input channels {in_channels} differ from the target's {target_config.in_channels}."
        )
    kwargs = dict(vars(target_config))
    kwargs["num_layers"] = num_layers
    kwargs["num_attention_heads"] = dim // head_dim
    kwargs["ffn_dim"] = shapes["blocks.0.ffn.0.weight"][0]
    return kwargs


def _iterate_weights(files: list[str]) -> Iterator[tuple[str, torch.Tensor]]:
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                yield name, handle.get_tensor(name)


def load_draft_transformer(
    model: str,
    target: CausalLingBotWorldTransformer3DModel,
    od_config: OmniDiffusionConfig,
    device: torch.device,
) -> CausalLingBotWorldTransformer3DModel:
    files = _draft_weight_files(model)
    kwargs = draft_transformer_kwargs(_checkpoint_shapes(files), target)
    with set_default_torch_dtype(od_config.dtype), set_current_diffusion_config(od_config), torch.device(device):
        draft = CausalLingBotWorldTransformer3DModel(**kwargs, quant_config=None, prefix="draft_transformer")
    loaded = draft.load_weights(_iterate_weights(files))
    missing = {name for name, _ in draft.named_parameters()} - loaded
    if missing:
        raise ValueError(f"LingBot draft checkpoint is missing {len(missing)} parameters, e.g. {sorted(missing)[:5]}.")
    for module in draft.modules():
        quant_method = getattr(module, "quant_method", None)
        if isinstance(quant_method, QuantizeMethodBase):
            quant_method.process_weights_after_loading(module)
    parallel_config = od_config.parallel_config
    if int(parallel_config.sequence_parallel_size or 1) > 1:
        plan = get_sp_plan_from_model(draft)
        if plan is None:
            raise ValueError("The LingBot draft transformer has no sequence-parallel plan.")
        sp_config = SequenceParallelConfig(
            ulysses_degree=parallel_config.ulysses_degree,
            ring_degree=parallel_config.ring_degree,
            allgather_degree=parallel_config.allgather_degree,
        )
        apply_sequence_parallel(draft, sp_config, plan)
    draft.eval()
    draft.requires_grad_(False)
    logger.info(
        "Loaded LingBot draft transformer from %s: layers=%d heads=%d ffn=%d",
        model,
        kwargs["num_layers"],
        kwargs["num_attention_heads"],
        kwargs["ffn_dim"],
    )
    return draft


# ── one speculative block ─────────────────────────────────────────────────


@dataclass
class _PendingBlock:
    """Inputs of the block the pipeline is stepping through."""

    initial_latents: torch.Tensor
    condition: torch.Tensor
    camera: torch.Tensor
    prompt_embeds: torch.Tensor
    ar: ARBlockContext
    start_frame: int
    camera_cache: CameraModulationCache | None
    camera_pose: torch.Tensor | None
    timesteps: list[float] = field(default_factory=list)
    sigmas: list[float] = field(default_factory=list)
    noises: list[torch.Tensor] = field(default_factory=list)


class SpeculativeLingBotDMDBlockRunner(LingBotDMDBlockRunner):
    """Runs a bound LingBot block as draft, one target probe and routed correction.

    The pipeline still drives the native four steps. With a bound session the
    probes only record their inputs, the first transitions draw the re-noise
    samples from the request generator exactly as the native sampler does,
    and the final transition runs the speculative block. Unbound
    (request-local) blocks run natively.

    One block is in flight at a time: AR-Diffusion runs ``max_num_seqs=1``.
    """

    def __init__(
        self,
        transformer: CausalLingBotWorldTransformer3DModel,
        draft_transformer: CausalLingBotWorldTransformer3DModel,
        *,
        device: torch.device,
        enforce_eager: bool,
        speculator: LingBotWorldSpeculator,
    ) -> None:
        super().__init__(transformer, device=device, enforce_eager=enforce_eager)
        self.draft = LingBotDMDBlockRunner(draft_transformer, device=device, enforce_eager=enforce_eager)
        self.speculator = speculator
        self._block: _PendingBlock | None = None
        self._draft_camera_cache: CameraModulationCache | None = None
        self.last_decision: ChunkDecision | None = None

    def probe_step(
        self,
        *,
        current_latents: torch.Tensor,
        condition: torch.Tensor,
        camera: torch.Tensor,
        prompt_embeds: torch.Tensor,
        cache: LingBotTransformerCache | None,
        ar: ARBlockContext | None,
        start_frame: int,
        timestep_value: float,
        step_index: int,
        camera_cache: CameraModulationCache | None = None,
        camera_pose: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if ar is None:
            return super().probe_step(
                current_latents=current_latents,
                condition=condition,
                camera=camera,
                prompt_embeds=prompt_embeds,
                cache=cache,
                ar=ar,
                start_frame=start_frame,
                timestep_value=timestep_value,
                step_index=step_index,
                camera_cache=camera_cache,
                camera_pose=camera_pose,
            )
        if step_index == 0:
            self._block = _PendingBlock(
                initial_latents=current_latents,
                condition=condition,
                camera=camera,
                prompt_embeds=prompt_embeds,
                ar=ar,
                start_frame=start_frame,
                camera_cache=camera_cache,
                camera_pose=camera_pose,
            )
            self._draft_camera_cache = CameraModulationCache()
        block = self._block
        if block is None or step_index != len(block.timesteps):
            raise RuntimeError("LingBot speculative probes must run in schedule order from step 0.")
        block.timesteps.append(float(timestep_value))
        # The flow is unused: the final transition produces the block.
        return torch.zeros_like(current_latents)

    def apply_transition(
        self,
        current_latents: torch.Tensor,
        flow_prediction: torch.Tensor,
        sigma: float,
        *,
        next_sigma: float | None,
        generator: torch.Generator,
    ) -> torch.Tensor:
        block = self._block
        if block is None:
            return super().apply_transition(
                current_latents, flow_prediction, sigma, next_sigma=next_sigma, generator=generator
            )
        block.sigmas.append(float(sigma))
        if next_sigma is not None:
            # Same draw, in the same order, as the native transition.
            noise = randn_tensor(current_latents.shape, generator=generator, device=self.device, dtype=torch.float32)
            block.noises.append(noise)
            return current_latents
        self._block = None
        return self._speculate(block)

    def commit_block_kv(
        self,
        *,
        latents: torch.Tensor,
        condition: torch.Tensor,
        camera: torch.Tensor,
        prompt_embeds: torch.Tensor,
        cache: LingBotTransformerCache | None,
        ar: ARBlockContext | None,
        start_frame: int,
        camera_cache: CameraModulationCache | None = None,
        camera_pose: torch.Tensor | None = None,
    ) -> None:
        super().commit_block_kv(
            latents=latents,
            condition=condition,
            camera=camera,
            prompt_embeds=prompt_embeds,
            cache=cache,
            ar=ar,
            start_frame=start_frame,
            camera_cache=camera_cache,
            camera_pose=camera_pose,
        )
        if ar is None:
            return
        # The draft history follows the committed latent, whichever route chose it.
        draft_camera_cache = self._draft_camera_cache
        self._draft_camera_cache = None
        self.draft.commit_block_kv(
            latents=latents,
            condition=condition,
            camera=camera,
            prompt_embeds=prompt_embeds,
            cache=None,
            ar=self._draft_context(prompt_embeds),
            start_frame=start_frame,
            camera_cache=draft_camera_cache,
        )

    # ── speculation ───────────────────────────────────────────────────────

    def _draft_context(self, prompt_embeds: torch.Tensor) -> ARBlockContext:
        state = self.speculator.draft_state
        caches = self.speculator.draft_text_caches(self.draft.transformer, prompt_embeds)
        return ARBlockContext(state=state, cross_attention=caches, branch=_DRAFT_BRANCH)

    def _denoise(
        self,
        flow: Callable[[torch.Tensor, int], torch.Tensor],
        block: _PendingBlock,
        latents: torch.Tensor,
        first_step: int,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run the DMD sampler from ``first_step``; return x0 and each stage's input."""
        num_steps = len(block.timesteps)
        stage_inputs: list[torch.Tensor] = []
        clean = latents
        for step in range(first_step, num_steps):
            stage_inputs.append(latents)
            # Identical arithmetic to LingBotDMDBlockRunner.apply_transition.
            clean = latents - block.sigmas[step] * flow(latents, step).float()
            if step + 1 < num_steps:
                next_sigma = block.sigmas[step + 1]
                latents = (1.0 - next_sigma) * clean + next_sigma * block.noises[step]
        return clean, stage_inputs

    def _speculate(self, block: _PendingBlock) -> torch.Tensor:
        num_steps = len(block.timesteps)
        if len(block.sigmas) != num_steps or len(block.noises) != num_steps - 1:
            raise RuntimeError("LingBot speculative block did not record a complete schedule.")
        draft_context = self._draft_context(block.prompt_embeds)
        draft_camera_cache = self._draft_camera_cache

        def target_flow(latents: torch.Tensor, step: int) -> torch.Tensor:
            return LingBotDMDBlockRunner.probe_step(
                self,
                current_latents=latents,
                condition=block.condition,
                camera=block.camera,
                prompt_embeds=block.prompt_embeds,
                cache=None,
                ar=block.ar,
                start_frame=block.start_frame,
                timestep_value=block.timesteps[step],
                step_index=step,
                camera_cache=block.camera_cache,
                camera_pose=block.camera_pose,
            )

        def draft_flow(latents: torch.Tensor, step: int) -> torch.Tensor:
            return self.draft.probe_step(
                current_latents=latents,
                condition=block.condition,
                camera=block.camera,
                prompt_embeds=block.prompt_embeds,
                cache=None,
                ar=draft_context,
                start_frame=block.start_frame,
                timestep_value=block.timesteps[step],
                step_index=step,
                camera_cache=draft_camera_cache,
            )

        # The draft uses the target's noise, so its stage inputs are already
        # aligned with the target's noise grid (SpecWM eq. 3).
        draft_stage_inputs: list[torch.Tensor] = []

        def propose() -> torch.Tensor:
            clean, stage_inputs = self._denoise(draft_flow, block, block.initial_latents, 0)
            draft_stage_inputs.extend(stage_inputs)
            return clean

        def probe() -> torch.Tensor:
            final = num_steps - 1
            latents = draft_stage_inputs[final]
            return latents - block.sigmas[final] * target_flow(latents, final).float()

        def refine(steps: int) -> torch.Tensor:
            first = num_steps - steps
            clean, _ = self._denoise(target_flow, block, draft_stage_inputs[first], first)
            return clean

        def generate() -> torch.Tensor:
            clean, _ = self._denoise(target_flow, block, block.initial_latents, 0)
            return clean

        transition = self.speculator.is_control_transition(block.camera, start_frame=block.start_frame)
        latents, decision = self.speculator.run_chunk(
            SpeculativeChunkOps(propose=propose, probe=probe, refine=refine, generate=generate),
            transition=transition,
        )
        self.last_decision = decision
        return latents


# ── speculator ────────────────────────────────────────────────────────────


class LingBotWorldSpeculator(BaseARDiffusionSpeculator):
    """Separate-weight LingBot draft, e.g. the 1.3B causal-fast checkpoint."""

    def __init__(
        self,
        od_config: OmniDiffusionConfig,
        config: ARDiffusionSpeculativeConfig,
        device: torch.device | None,
    ) -> None:
        super().__init__(od_config, config, device)
        if config.options:
            raise ValueError(f"lingbot_world_draft accepts no options, got {sorted(config.options)}.")
        num_steps = len(LINGBOT_DMD_TIMESTEPS)
        if max(config.refine_schedule) > num_steps:
            raise ValueError(f"LingBot refine_schedule entries must not exceed its {num_steps} DMD steps.")
        self.draft_transformer: CausalLingBotWorldTransformer3DModel | None = None
        self._camera_signatures: dict[str, torch.Tensor] = {}
        self._text_sources: dict[str, tuple[torch.Tensor, int]] = {}

    def load_model(self, pipeline: object) -> None:
        if not isinstance(pipeline, LingBotWorldCausalDMDPipeline):
            raise TypeError("lingbot_world_draft requires LingBotWorldCausalDMDPipeline.")
        if pipeline._reuse_last_step_kv:
            raise ValueError("Speculative LingBot does not support lingbot_reuse_last_step_kv.")
        if pipeline._first_block_kv_cpu_limit_bytes:
            raise ValueError("Speculative LingBot does not support lingbot_share_first_block_kv.")
        if pipeline._worldkv_config is not None:
            raise ValueError("Speculative LingBot does not support worldkv.")
        if self.config.model is None:
            raise ValueError("lingbot_world_draft requires a draft checkpoint in 'model'.")
        target = pipeline.transformer
        self.draft_transformer = load_draft_transformer(self.config.model, target, self.od_config, pipeline.device)
        pipeline._dmd_block_runner = SpeculativeLingBotDMDBlockRunner(
            target,
            self.draft_transformer,
            device=pipeline.device,
            enforce_eager=bool(self.od_config.enforce_eager),
            speculator=self,
        )

    def _require_draft(self) -> CausalLingBotWorldTransformer3DModel:
        if self.draft_transformer is None:
            raise RuntimeError("The LingBot draft transformer is not loaded.")
        return self.draft_transformer

    def draft_kv_cache_spec(self, target_spec: ARDiffusionKVCacheSpec) -> ARDiffusionKVCacheSpec:
        draft = self._require_draft()
        config = draft.config
        sp_size = int(self.od_config.parallel_config.ulysses_degree)
        camera_tokens = target_spec.tokens_per_frame * target_spec.frames_per_block
        element_size = torch.empty((), dtype=draft.dtype).element_size()
        # Per-layer camera scale and shift for one block, as the target declares.
        camera_bytes = (
            2
            * int(config.num_layers)
            * ((camera_tokens + sp_size - 1) // sp_size)
            * int(config.num_attention_heads)
            * int(config.attention_head_dim)
            * element_size
        )
        cross_heads = int(draft.blocks[0].cross_attn.num_local_heads)
        cross_attention = tuple(
            dataclasses.replace(cache, num_kv_heads=cross_heads) for cache in target_spec.cross_attention
        )
        return dataclasses.replace(
            target_spec,
            num_layers=int(config.num_layers),
            num_kv_heads=int(draft.blocks[0].self_attn.num_sp_heads),
            head_size=int(config.attention_head_dim),
            cross_attention=cross_attention,
            model_owned_state_bytes_per_session=camera_bytes,
        )

    def reset_model_session(self, session_id: str) -> None:
        self._camera_signatures.pop(session_id, None)
        self._text_sources.pop(session_id, None)

    def is_control_transition(self, camera: torch.Tensor, *, start_frame: int) -> bool:
        """Whether this block's camera conditioning departs from the previous block's.

        The block's folded Plücker embedding is reduced to one value per
        channel and frame; a relative L1 change above ``transition_tolerance``
        counts as a control switch. A session's first block always does.
        """
        session_id = self.bound_session_id
        signature = camera.float().mean(dim=(-2, -1)).flatten()
        previous = self._camera_signatures.get(session_id)
        self._camera_signatures[session_id] = signature
        if start_frame == 0 or previous is None or previous.shape != signature.shape:
            return True
        change = float((signature - previous).abs().sum() / (previous.abs().sum() + 1e-6))
        return change > self.config.transition_tolerance

    def draft_text_caches(
        self,
        draft: CausalLingBotWorldTransformer3DModel,
        prompt_embeds: torch.Tensor,
    ) -> list[LingBotAttentionCache]:
        """Draft cross-attention K/V for the prompt, rebuilt when the prompt changes."""
        session_id = self.bound_session_id
        state = self.draft_state
        source = self._text_sources.get(session_id)
        if source is None:
            revision = 0
        else:
            previous, revision = source
            if previous is not prompt_embeds:
                if previous.shape != prompt_embeds.shape:
                    revision += 1
                elif not torch.equal(previous, prompt_embeds):
                    revision += 1
        self._text_sources[session_id] = (prompt_embeds, revision)
        cross_attention = draft.blocks[0].cross_attn
        identity = ConditioningKVIdentity(
            cache_name=_DRAFT_TEXT_CACHE,
            kv_branch=_DRAFT_BRANCH,
            condition_revision=(revision, str(prompt_embeds.device)),
            projection_revision=0,
            projection_owner=id(draft),
            representation=ConditioningKVRepresentation(
                dtype=state.kv_cache.dtype,
                device=state.kv_cache.device,
                layout="BSND",
                kv_length=prompt_embeds.shape[1],
                local_heads=cross_attention.num_local_heads,
                head_size=cross_attention.head_dim,
                batch_size=prompt_embeds.shape[0],
            ),
        )
        scope = state.conditioning_kv
        layers = scope.lookup(identity)
        if layers is None:
            ticket = scope.begin_build(identity)
            projected_text = draft.text_embedding(prompt_embeds)
            scope.publish(ticket, _project_text_layer_kv(draft.blocks, projected_text))
            layers = scope.lookup(identity)
            assert layers is not None
        return [
            LingBotAttentionCache(
                key=layer["k"],
                value=layer["v"],
                end=prompt_embeds.shape[1],
                absolute_end=prompt_embeds.shape[1],
                last_start=0,
            )
            for layer in layers
        ]
