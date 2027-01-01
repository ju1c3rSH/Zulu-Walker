from __future__ import annotations

import importlib
import importlib.metadata
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml

from framework.runtime.descriptor import DomainContext, ModuleDescriptor, RuntimeModule

_DEFAULT_MODULES_DIR = Path(__file__).resolve().parents[2] / "modules"
_ENTRY_POINT_GROUP = "zulu.modules"


def _tuple_of_str(value: Any) -> tuple[str, ...]:
    if not value:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(str(x) for x in value)


def _descriptor_from_mapping(name: str, data: dict[str, Any]) -> ModuleDescriptor:
    entrypoint = str(data.get("entrypoint") or "").strip()
    if not entrypoint:
        raise ValueError(f"Module '{name}' metadata missing 'entrypoint'")
    raw_interval = data.get("interval_s")
    interval_s: Optional[float] = None
    if raw_interval is not None:
        interval_s = float(raw_interval)
        if interval_s <= 0.0:
            raise ValueError(f"Module '{name}' interval_s must be > 0, got {raw_interval!r}")
    return ModuleDescriptor(
        name=str(data.get("name") or name),
        entrypoint=entrypoint,
        platforms=_tuple_of_str(data.get("platforms")),
        default_domain=str(data.get("default_domain") or "core"),
        hal_requires=_tuple_of_str(data.get("hal_requires")),
        hal_optional=_tuple_of_str(data.get("hal_optional")),
        depends_on=_tuple_of_str(data.get("depends_on")),
        config_key=data.get("config_key"),
        interval_s=interval_s,
    )


def discover_module_descriptor(
    name: str,
    *,
    entrypoint: Optional[str] = None,
    modules_dir: Optional[Path] = None,
    overrides: Optional[dict[str, Any]] = None,
) -> ModuleDescriptor:
    """Resolve module metadata without importing any module Python code."""
    base_dir = modules_dir or _DEFAULT_MODULES_DIR
    yaml_path = base_dir / name / "module.yaml"

    if yaml_path.is_file():
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Invalid module.yaml for '{name}': expected mapping")
        merged = dict(raw)
        if entrypoint:
            merged["entrypoint"] = entrypoint
        if overrides:
            merged.update({k: v for k, v in overrides.items() if v is not None})
        return _descriptor_from_mapping(name, merged)

    if entrypoint:
        data: dict[str, Any] = {"name": name, "entrypoint": entrypoint}
        if overrides:
            data.update({k: v for k, v in overrides.items() if v is not None})
        return _descriptor_from_mapping(name, data)

    eps = importlib.metadata.entry_points(group=_ENTRY_POINT_GROUP)
    for ep in eps:
        if ep.name == name:
            return ModuleDescriptor(name=name, entrypoint=ep.value)

    pkg_dir = base_dir / name
    if (pkg_dir / "__init__.py").is_file() or (base_dir / f"{name}.py").is_file():
        return ModuleDescriptor(name=name, entrypoint=f"modules.{name}")

    raise FileNotFoundError(
        f"Module '{name}' has no module.yaml, inline entrypoint, entry_point, or package under {base_dir}"
    )


def filter_by_platform(
    descriptors: Sequence[ModuleDescriptor],
    platform: Optional[str],
) -> list[ModuleDescriptor]:
    """Keep only descriptors eligible on ``platform`` without importing Python code."""
    out: list[ModuleDescriptor] = []
    for desc in descriptors:
        if not desc.platforms or platform in desc.platforms:
            out.append(desc)
    return out


def sort_by_depends_on(descriptors: Sequence[ModuleDescriptor]) -> list[ModuleDescriptor]:
    """Topologically order modules within a domain according to ``depends_on``."""
    by_name = {d.name: d for d in descriptors}
    if len(by_name) != len(descriptors):
        raise ValueError("Duplicate module names in domain")

    for d in descriptors:
        for dep in d.depends_on:
            if dep not in by_name:
                raise ValueError(
                    f"Module '{d.name}' depends on '{dep}', which is not in the same domain"
                )

    state: dict[str, int] = {}
    ordered: list[ModuleDescriptor] = []

    def _visit(name: str) -> None:
        mark = state.get(name, 0)
        if mark == 2:
            return
        if mark == 1:
            raise ValueError(f"Cyclic depends_on involving module '{name}'")
        state[name] = 1
        for dep in by_name[name].depends_on:
            _visit(dep)
        state[name] = 2
        ordered.append(by_name[name])

    for d in descriptors:
        _visit(d.name)
    return ordered


class _LegacyModuleAdapter:
    """Adapt a legacy ``init/start/loop/stop`` module to ``RuntimeModule``."""

    def __init__(self, mod: Any) -> None:
        self._mod = mod

    def setup(self, ctx: DomainContext) -> None:
        init_fn = getattr(self._mod, "init", None)
        if callable(init_fn):
            init_fn(
                machine=ctx.machine,
                event_bus=ctx.event_bus,
                wdt_feed=ctx.wdt_feed,
                config=ctx.config,
            )

    def start(self) -> None:
        start_fn = getattr(self._mod, "start", None)
        if callable(start_fn):
            start_fn()

    def step(self) -> bool:
        loop_fn = getattr(self._mod, "loop", None)
        if callable(loop_fn):
            return bool(loop_fn())
        return False

    def stop(self) -> None:
        stop_fn = getattr(self._mod, "stop", None)
        if callable(stop_fn):
            stop_fn()


def instantiate_module(descriptor: ModuleDescriptor) -> RuntimeModule:
    """Import ``descriptor.entrypoint`` lazily and return a ``RuntimeModule`` instance."""
    mod_path, sep, attr = descriptor.entrypoint.partition(":")
    if not mod_path:
        raise ValueError(f"Invalid entrypoint {descriptor.entrypoint!r} for '{descriptor.name}'")
    mod = importlib.import_module(mod_path)
    if sep and attr:
        target = getattr(mod, attr)
        instance = target() if callable(target) else target
        return instance
    return _LegacyModuleAdapter(mod)
