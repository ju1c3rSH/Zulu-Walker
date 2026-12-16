"""Configuration schema parsing and validation for the AI layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

from framework.ai.types import (
    E_BACKEND_UNAVAILABLE,
    E_CONTRACT_MISSING,
    E_MODEL_CONFLICT,
    E_MODEL_TYPE_UNSUPPORTED,
    ManifestError,
    ModelConfigError,
)

__all__ = [
    "AIConfig",
    "DEFAULT_SWITCH_TIMEOUT_MS",
    "ModelSpec",
    "parse_ai_config",
]

DEFAULT_SWITCH_TIMEOUT_MS = 2000


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Declarative specification for one registered model."""

    name: str
    model: str
    task: str = "detect"
    manifest: str = ""
    family: str = "auto"
    backend: str = ""
    preload: bool = False
    warmup: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)
    model_type: str = "auto"

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ManifestError("model spec requires a non-empty 'name'")
        if not self.model or not isinstance(self.model, str):
            raise ManifestError(f"model '{self.name}' requires a non-empty 'model' path")


@dataclass(frozen=True, slots=True)
class AIConfig:
    """Top-level ``ai:`` configuration block."""

    backend: str
    switch_timeout_ms: int = DEFAULT_SWITCH_TIMEOUT_MS
    preload_budget_ms: Optional[int] = None
    runtime: dict[str, Any] = field(default_factory=dict)
    models: tuple[ModelSpec, ...] = ()
    active: str = ""


def _mapping(raw: Any, field_name: str) -> dict[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ModelConfigError(
            f"ai.{field_name} must be a mapping, got {type(raw).__name__}",
            E_CONTRACT_MISSING,
        )
    return dict(raw)


def parse_ai_config(
    raw: Mapping[str, Any],
    *,
    default_backend: str = "",
) -> AIConfig:
    """Parse and validate a raw ``ai`` YAML mapping into an ``AIConfig``.

    Supports both the v2 keys (``backend``, ``name``, ``params``) and legacy
    v1 keys (``engine``, ``nick_name``, ``model_type``) so existing configs
    migrate smoothly.
    """
    if not isinstance(raw, Mapping):
        raise ModelConfigError("ai config must be a mapping", E_CONTRACT_MISSING)

    backend = str(raw.get("backend") or raw.get("engine") or default_backend or "").strip()
    if not backend:
        raise ModelConfigError(
            "ai.backend (or ai.engine) must be specified explicitly",
            E_BACKEND_UNAVAILABLE,
        )

    switch_timeout_ms = int(raw.get("switch_timeout_ms", DEFAULT_SWITCH_TIMEOUT_MS))
    if switch_timeout_ms <= 0:
        raise ModelConfigError(
            f"ai.switch_timeout_ms must be > 0, got {switch_timeout_ms}",
            E_CONTRACT_MISSING,
        )

    raw_budget = raw.get("preload_budget_ms")
    preload_budget_ms: Optional[int] = None
    if raw_budget is not None:
        preload_budget_ms = int(raw_budget)
        if preload_budget_ms < 0:
            raise ModelConfigError(
                f"ai.preload_budget_ms must be >= 0, got {preload_budget_ms}",
                E_CONTRACT_MISSING,
            )

    top_runtime = _mapping(raw.get("runtime"), "runtime")
    raw_models = raw.get("models", ())
    if raw_models is None:
        raw_models = ()
    if not isinstance(raw_models, (list, tuple)):
        raise ModelConfigError("ai.models must be a list", E_CONTRACT_MISSING)

    specs: list[ModelSpec] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(raw_models):
        if not isinstance(item, Mapping):
            raise ModelConfigError(
                f"ai.models[{idx}] must be a mapping", E_CONTRACT_MISSING
            )
        name = str(item.get("name") or item.get("nick_name") or "").strip()
        if not name:
            raise ManifestError(f"ai.models[{idx}] is missing 'name'")
        if name in seen_names:
            raise ModelConfigError(
                f"duplicate model name '{name}' in ai.models", E_MODEL_CONFLICT
            )
        seen_names.add(name)

        model_path = str(item.get("model") or "").strip()
        if not model_path:
            raise ManifestError(f"model '{name}' is missing 'model' path")

        model_runtime = {**top_runtime, **_mapping(item.get("runtime"), f"models[{name}].runtime")}
        params = _mapping(item.get("params"), f"models[{name}].params")
        specs.append(
            ModelSpec(
                name=name,
                model=model_path,
                task=str(item.get("task") or "detect").strip(),
                manifest=str(item.get("manifest") or "").strip(),
                family=str(item.get("family") or item.get("model_type") or "auto").strip(),
                backend=str(item.get("backend") or backend).strip(),
                preload=bool(item.get("preload", False)),
                warmup=bool(item.get("warmup", False)),
                params=params,
                runtime=model_runtime,
                model_type=str(item.get("model_type") or "auto").strip(),
            )
        )

    active = str(raw.get("active") or "").strip()
    if active and active not in seen_names:
        raise ModelConfigError(
            f"ai.active '{active}' is not registered in ai.models {sorted(seen_names)}",
            E_MODEL_TYPE_UNSUPPORTED,
        )

    return AIConfig(
        backend=backend,
        switch_timeout_ms=switch_timeout_ms,
        preload_budget_ms=preload_budget_ms,
        runtime=top_runtime,
        models=tuple(specs),
        active=active,
    )
