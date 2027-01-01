from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from framework.hal.machine import platform_supports_process
from framework.runtime.descriptor import IsolationMode, ModuleDescriptor
from framework.runtime.loader import (
    discover_module_descriptor,
    filter_by_platform,
    sort_by_depends_on,
)
from framework.runtime.resources import (
    parse_custom_resources,
    validate_domain_resources,
    validate_module_resources,
    validate_resource_names,
)
from framework.runtime.spec import ChannelSpec, DomainSpec, LinkSpec, RuntimePlan
from framework.runtime.topology import validate_topology
from utils.cpu_affinity import validate_cores

_VALID_DOMAIN_MODES = ("in_process", "thread", "process", "auto")
_VALID_CHANNEL_KINDS = ("slot", "frame_slot", "cmd_queue", "event_bridge")
_VALID_RESTART_POLICIES = ("never", "backoff")


def _resolve_domain_mode(raw_mode: Any, platform: str, domain_name: str) -> IsolationMode:
    if domain_name == "core":
        if raw_mode is not None and str(raw_mode) != "in_process":
            raise ValueError(f"Built-in domain 'core' must use mode='in_process', got {raw_mode!r}")
        return "in_process"

    mode = "in_process" if raw_mode is None else str(raw_mode)
    if mode not in _VALID_DOMAIN_MODES:
        raise ValueError(
            f"Invalid mode={raw_mode!r} for domain '{domain_name}'; expected {_VALID_DOMAIN_MODES}"
        )
    supports_proc = platform_supports_process(platform)
    if mode == "auto":
        return "process" if supports_proc else "thread"
    if mode == "process" and not supports_proc:
        raise ValueError(
            f"Domain '{domain_name}' mode='process' is not supported on {platform} (use 'thread' or 'auto')"
        )
    return mode  # type: ignore[return-value]


def _camera_frame_bytes(cameras: Any, camera_id: str, owner: str) -> int:
    if not isinstance(cameras, list):
        raise ValueError(f"{owner}: size_from_camera='{camera_id}' requires top-level 'cameras' list")
    for cam in cameras:
        if isinstance(cam, Mapping) and str(cam.get("camera_id", "")) == camera_id:
            raw_w = cam.get("width")
            raw_h = cam.get("height")
            raw_ch = cam.get("channels")
            w = 0 if raw_w is None else int(raw_w)
            h = 0 if raw_h is None else int(raw_h)
            ch = 3 if raw_ch is None else int(raw_ch)
            if w <= 0 or h <= 0 or ch <= 0:
                raise ValueError(
                    f"{owner}: camera '{camera_id}' has invalid dimensions ({w}x{h}x{ch})"
                )
            return w * h * ch
    raise ValueError(f"{owner}: size_from_camera='{camera_id}' not found in 'cameras'")


def _parse_channels(
    raw_channels: Any,
    domain_name: str,
    cameras: Any,
) -> dict[str, ChannelSpec]:
    if raw_channels is None:
        return {}
    if not isinstance(raw_channels, Mapping):
        raise ValueError(f"Domain '{domain_name}' channels must be a mapping")
    parsed: dict[str, ChannelSpec] = {}
    for ch_name, raw in raw_channels.items():
        if not isinstance(raw, Mapping):
            raise ValueError(f"Channel '{domain_name}.{ch_name}' must be a mapping")
        kind = str(raw.get("kind") or "")
        if kind not in _VALID_CHANNEL_KINDS:
            raise ValueError(
                f"Invalid kind={kind!r} for channel '{domain_name}.{ch_name}'; "
                f"expected {_VALID_CHANNEL_KINDS}"
            )
        owner = f"Channel '{domain_name}.{ch_name}'"
        has_max = raw.get("max_bytes") is not None
        raw_sfc = raw.get("size_from_camera")
        size_from_camera: Optional[str] = None
        if raw_sfc is not None:
            if kind != "frame_slot":
                raise ValueError(f"{owner}: 'size_from_camera' is only valid for frame_slot channels")
            size_from_camera = str(raw_sfc).strip()
            if not size_from_camera:
                raise ValueError(f"{owner}: 'size_from_camera' must be non-empty")
        if kind == "frame_slot" and has_max and size_from_camera is not None:
            raise ValueError(f"{owner}: specify either 'max_bytes' or 'size_from_camera', not both")
        if kind == "frame_slot" and size_from_camera is not None:
            max_bytes = max(4096, _camera_frame_bytes(cameras, size_from_camera, owner))
        else:
            max_bytes = max(4096, int(raw.get("max_bytes", 1280 * 720 * 3)))
        events_raw = raw.get("events") or ()
        parsed[str(ch_name)] = ChannelSpec(
            name=str(ch_name),
            kind=kind,  # type: ignore[arg-type]
            codec=str(raw.get("codec", "json")),
            bytes=max(64, int(raw.get("bytes", 4096))),
            max_bytes=max_bytes,
            size_from_camera=size_from_camera,
            maxlen=max(1, int(raw.get("maxlen", 64))),
            events=tuple(str(e) for e in events_raw),
        )
    return parsed


def _as_name_tuple(raw: Any, field_name: str, channel: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        val = raw.strip()
        if not val:
            raise ValueError(f"Link for channel '{channel}' has empty '{field_name}'")
        return (val,)
    if isinstance(raw, (list, tuple)):
        items = tuple(str(x).strip() for x in raw)
        if any(not x for x in items):
            raise ValueError(f"Link for channel '{channel}' has empty entry in '{field_name}'")
        return items
    raise ValueError(f"Link for channel '{channel}' field '{field_name}' must be str or list")


def _parse_links(raw_links: Any) -> tuple[LinkSpec, ...]:
    if raw_links is None:
        return ()
    if not isinstance(raw_links, (list, tuple)):
        raise ValueError("Invalid 'links' section: expected list")
    parsed: list[LinkSpec] = []
    for entry in raw_links:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Invalid link entry: {entry!r}")
        channel = str(entry.get("channel") or "").strip()
        if not channel:
            raise ValueError(f"Link entry missing 'channel': {entry!r}")
        writers = _as_name_tuple(entry.get("writers"), "writers", channel)
        readers = _as_name_tuple(entry.get("readers"), "readers", channel)
        parsed.append(LinkSpec(channel=channel, writers=writers, readers=readers))
    return tuple(parsed)


def _parse_domain_spec(
    name: str,
    raw: Mapping[str, Any],
    platform: str,
    cameras: Any,
    extra_exclusive: Iterable[str],
    extra_shared: Iterable[str],
) -> DomainSpec:
    mode = _resolve_domain_mode(raw.get("mode"), platform, name)
    cores = validate_cores(raw.get("cores"), label=f"domain '{name}'")
    startup_timeout_s = float(raw.get("startup_timeout_s", 15.0))
    heartbeat_timeout_s = float(raw.get("heartbeat_timeout_s", 3.0))
    if startup_timeout_s <= 0.0:
        raise ValueError(f"domain '{name}'.startup_timeout_s must be > 0")
    if heartbeat_timeout_s <= 0.0:
        raise ValueError(f"domain '{name}'.heartbeat_timeout_s must be > 0")
    raw_tick_hz = raw.get("tick_hz")
    tick_hz: Optional[float] = None
    if raw_tick_hz is not None:
        tick_hz = float(raw_tick_hz)
        if tick_hz <= 0.0:
            raise ValueError(f"domain '{name}'.tick_hz must be > 0")
    restart_policy = str(raw.get("restart_policy", "never"))
    if restart_policy not in _VALID_RESTART_POLICIES:
        raise ValueError(
            f"domain '{name}'.restart_policy must be in {_VALID_RESTART_POLICIES}, got {restart_policy!r}"
        )
    resources = validate_resource_names(
        raw.get("resources") or (),
        owner=f"domain '{name}'",
        extra_exclusive=extra_exclusive,
        extra_shared=extra_shared,
    )
    runtime_cfg = dict(raw.get("runtime") or {})
    channels = _parse_channels(raw.get("channels"), name, cameras)
    return DomainSpec(
        name=name,
        mode=mode,
        cores=cores,
        critical=bool(raw.get("critical", False)),
        startup_timeout_s=startup_timeout_s,
        heartbeat_timeout_s=heartbeat_timeout_s,
        tick_delay_s=max(0.0, float(raw.get("tick_delay_s", 0.005))),
        tick_idle_s=max(0.0, float(raw.get("tick_idle_s", 0.001))),
        tick_hz=tick_hz,
        restart_policy=restart_policy,  # type: ignore[arg-type]
        runtime=runtime_cfg,
        resources=resources,
        channels=channels,
    )


def build_runtime_plan(
    cfg: Optional[dict[str, Any]],
    *,
    modules_dir: Optional[Path] = None,
) -> RuntimePlan:
    cfg_dict = dict(cfg or {})
    platform = str(cfg_dict.get("platform", "maixcam2"))
    extra_exc, extra_shd = parse_custom_resources(cfg_dict.get("custom_resources"))

    raw_domains = cfg_dict.get("domains")
    if raw_domains is None:
        raise ValueError("Config missing required 'domains' section")
    if not isinstance(raw_domains, Mapping):
        raise ValueError("Invalid 'domains' section: expected mapping")

    cameras = cfg_dict.get("cameras")
    domains: dict[str, DomainSpec] = {}
    for dname, draw in raw_domains.items():
        if not isinstance(draw, Mapping):
            raise ValueError(f"Domain '{dname}' config must be a mapping")
        domains[str(dname)] = _parse_domain_spec(
            str(dname), draw, platform, cameras, extra_exc, extra_shd
        )
    if "core" not in domains:
        domains["core"] = DomainSpec(name="core", mode="in_process")
    raw_modules = list(cfg_dict.get("modules") or [])
    links = _parse_links(cfg_dict.get("links"))

    validate_domain_resources(
        {name: spec.resources for name, spec in domains.items()},
        extra_exclusive=extra_exc,
        extra_shared=extra_shd,
    )

    grouped: dict[str, list[ModuleDescriptor]] = {name: [] for name in domains}
    for entry in raw_modules:
        if isinstance(entry, str):
            entry = {"id": entry, "enabled": True}
        if not isinstance(entry, Mapping):
            raise ValueError(f"Invalid module entry: {entry!r}")
        if not entry.get("enabled", True):
            continue
        mod_id = str(entry.get("id") or "").strip()
        if not mod_id:
            raise ValueError(f"Module entry missing 'id': {entry!r}")
        overrides = (
            {"interval_s": entry["interval_s"]} if entry.get("interval_s") is not None else None
        )
        desc = discover_module_descriptor(
            mod_id,
            entrypoint=(str(entry["entrypoint"]) if entry.get("entrypoint") else None),
            modules_dir=modules_dir,
            overrides=overrides,
        )
        if not filter_by_platform([desc], platform):
            continue
        target_domain = str(entry.get("domain") or desc.default_domain)
        if target_domain not in domains:
            raise ValueError(
                f"Module '{desc.name}' assigned to unknown domain '{target_domain}'"
            )
        validate_module_resources(
            desc,
            target_domain,
            domains[target_domain].resources,
            extra_exclusive=extra_exc,
            extra_shared=extra_shd,
        )
        grouped[target_domain].append(desc)

    for domain_name, descs in grouped.items():
        grouped[domain_name] = sort_by_depends_on(descs)

    plan = RuntimePlan(
        platform=platform,
        domains=domains,
        modules_by_domain=grouped,
        raw_config=cfg_dict,
        links=links,
    )
    validate_topology(plan)
    return plan
