# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Speculative chunk configuration for AR-Diffusion world models.

This mirrors vLLM's speculative-decoding setup: a deployment names a
``method`` and its options, and each method has a light ``SpeculatorConfig``
class naming the speculator implementation by qualified name. This module is
imported by the runner in every worker, so it must not import a speculator or
a model.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar

from vllm.utils.import_utils import resolve_obj_by_qualname

#: ``model_config`` key holding the deployment's speculative settings, next to
#: ``ar_diffusion_kv_config``.
AR_DIFFUSION_SPECULATIVE_CONFIG_KEY = "ar_diffusion_speculative_config"


class ARDiffusionSpeculatorConfig:
    """Describes one speculative method; subclasses name the implementation.

    Like vLLM's ``SpeculatorConfig``, a subclass lives next to its speculator
    and is resolved by method name, so the generic runtime never imports a
    model to learn whether speculation is enabled.
    """

    #: Fully-qualified name of the ``BaseARDiffusionSpeculator`` subclass.
    speculator_class: ClassVar[str]
    #: Whether ``ARDiffusionSpeculativeConfig.model`` must name a draft checkpoint.
    requires_draft_model: ClassVar[bool] = True


# Built-in methods are named by qualified config class, so registering them
# imports nothing until a deployment selects one.
_BUILTIN_METHODS: dict[str, str] = {
    "lingbot_world_draft": "vllm_omni.diffusion.models.lingbot_world.spec_config.LingBotWorldSpeculatorConfig",
}
_REGISTERED_METHODS: dict[str, type[ARDiffusionSpeculatorConfig]] = {}


def register_ar_diffusion_speculative_method(method: str, config_cls: type[ARDiffusionSpeculatorConfig]) -> None:
    """Register an out-of-tree speculative method."""
    if not method:
        raise ValueError("Speculative method name must be non-empty.")
    if not issubclass(config_cls, ARDiffusionSpeculatorConfig):
        raise TypeError(f"{config_cls!r} must subclass ARDiffusionSpeculatorConfig.")
    _REGISTERED_METHODS[method] = config_cls


def get_ar_diffusion_speculator_config(method: str) -> type[ARDiffusionSpeculatorConfig]:
    """Return the config class registered for ``method``."""
    registered = _REGISTERED_METHODS.get(method)
    if registered is not None:
        return registered
    qualname = _BUILTIN_METHODS.get(method)
    if qualname is None:
        known = sorted({*_BUILTIN_METHODS, *_REGISTERED_METHODS})
        raise ValueError(f"Unknown AR-Diffusion speculative method {method!r}; known methods: {known}.")
    config_cls = resolve_obj_by_qualname(qualname)
    if not isinstance(config_cls, type) or not issubclass(config_cls, ARDiffusionSpeculatorConfig):
        raise TypeError(f"{qualname} is not an ARDiffusionSpeculatorConfig subclass.")
    return config_cls


def _number(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}.")
    number = float(value)
    if math.isnan(number) or number < 0:
        raise ValueError(f"{field_name} must be non-negative, got {value!r}.")
    return number


def _count(value: object, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {value!r}.")
    return value


@dataclass(frozen=True)
class ARDiffusionSpeculativeConfig:
    """Deployment settings for speculative chunk generation.

    A chunk is drafted, probed once by the target at its final denoise stage,
    and routed by the relative L1 error between the two clean latents:
    below ``tau_accept`` the draft is kept, below ``tau_reject`` the target
    refines it for ``refine_schedule[age]`` stages, otherwise the target
    regenerates it. ``age`` counts chunks since the last control transition.
    ``burst_reject_count`` consecutive rejections switch the next
    ``burst_fallback_chunks`` chunks to target-only generation; zero disables
    that fallback.

    The thresholds depend on the draft/target pair, resolution and chunk size
    and have no portable default. ``tau_accept = tau_reject = 0`` rejects every
    chunk (target-only output) and ``inf`` accepts every chunk (draft-only
    output); both are useful equivalence checks.
    """

    method: str
    tau_accept: float
    tau_reject: float
    model: str | None = None
    refine_schedule: tuple[int, ...] = (3, 2, 1)
    burst_reject_count: int = 2
    burst_fallback_chunks: int = 4
    #: Relative change of a chunk's control conditioning that counts as a
    #: control transition (the model defines what it compares).
    transition_tolerance: float = 0.1
    #: Method-specific options, validated by the speculator.
    options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or not self.method:
            raise ValueError("ar_diffusion_speculative_config.method must be a non-empty string.")
        tau_accept = _number(self.tau_accept, field_name="tau_accept")
        tau_reject = _number(self.tau_reject, field_name="tau_reject")
        if tau_accept > tau_reject:
            raise ValueError(f"tau_accept ({tau_accept}) must not exceed tau_reject ({tau_reject}).")
        schedule = tuple(self.refine_schedule)
        if not schedule:
            raise ValueError("refine_schedule must contain at least one entry.")
        for steps in schedule:
            if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
                raise ValueError(f"refine_schedule entries must be positive integers, got {schedule!r}.")
        if self.model is not None and (not isinstance(self.model, str) or not self.model):
            raise ValueError("ar_diffusion_speculative_config.model must be a non-empty string when given.")
        if not isinstance(self.options, Mapping):
            raise ValueError("ar_diffusion_speculative_config.options must be a mapping.")
        object.__setattr__(self, "tau_accept", tau_accept)
        object.__setattr__(self, "tau_reject", tau_reject)
        object.__setattr__(self, "refine_schedule", schedule)
        object.__setattr__(self, "burst_reject_count", _count(self.burst_reject_count, field_name="burst_reject_count"))
        object.__setattr__(
            self, "burst_fallback_chunks", _count(self.burst_fallback_chunks, field_name="burst_fallback_chunks")
        )
        object.__setattr__(
            self, "transition_tolerance", _number(self.transition_tolerance, field_name="transition_tolerance")
        )
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))

    @property
    def speculator_config(self) -> type[ARDiffusionSpeculatorConfig]:
        return get_ar_diffusion_speculator_config(self.method)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> ARDiffusionSpeculativeConfig:
        known = {
            "method",
            "model",
            "tau_accept",
            "tau_reject",
            "refine_schedule",
            "burst_reject_count",
            "burst_fallback_chunks",
            "transition_tolerance",
            "options",
        }
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown ar_diffusion_speculative_config fields: {sorted(unknown)}.")
        for required in ("method", "tau_accept", "tau_reject"):
            if required not in raw:
                raise ValueError(f"ar_diffusion_speculative_config.{required} is required.")
        values = dict(raw)
        if "refine_schedule" in values:
            values["refine_schedule"] = tuple(values["refine_schedule"])
        config = cls(**values)
        if config.speculator_config.requires_draft_model and config.model is None:
            raise ValueError(f"Speculative method {config.method!r} requires a draft checkpoint in 'model'.")
        return config


def resolve_ar_diffusion_speculative_config(od_config: object) -> ARDiffusionSpeculativeConfig | None:
    """Read the optional speculative settings from ``od_config.model_config``."""
    model_config = getattr(od_config, "model_config", None)
    if not isinstance(model_config, Mapping):
        return None
    raw = model_config.get(AR_DIFFUSION_SPECULATIVE_CONFIG_KEY)
    if raw is None:
        return None
    if isinstance(raw, ARDiffusionSpeculativeConfig):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"model_config.{AR_DIFFUSION_SPECULATIVE_CONFIG_KEY} must be a mapping.")
    return ARDiffusionSpeculativeConfig.from_dict(raw)
