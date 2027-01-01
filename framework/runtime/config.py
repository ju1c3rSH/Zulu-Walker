from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from framework.hal.machine import (
    parse_process_config,
    platform_supports_process,
    resolve_runtime_mode,
)
from framework.runtime.descriptor import IsolationMode, ModuleDescriptor
from framework.runtime.loader import (
    discover_module_descriptor,
    filter_by_platform,
    sort_by_depends_on,
)
from framework.runtime.resources import (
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


def _parse_channels(raw_channels: Any, domain_name: str) -> dict[str, ChannelSpec]:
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
        events_raw = raw.get("events") or ()
        parsed[str(ch_name)] = ChannelSpec(
            name=str(ch_name),
            kind=kind,  # type: ignore[arg-type]
            codec=str(raw.get("codec", "json")),
            bytes=max(64, int(raw.get("bytes", 4096))),
            max_bytes=max(4096, int(raw.get("max_bytes", 1280 * 720 * 3))),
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


def _parse_domain_spec(name: str, raw: Mapping[str, Any], platform: str) -> DomainSpec:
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
    resources = validate_resource_names(raw.get("resources") or (), owner=f"domain '{name}'")
    runtime_cfg = dict(raw.get("runtime") or {})
    channels = _parse_channels(raw.get("channels"), name)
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


def _legacy_to_domains(
    cfg: dict[str, Any],
    display_remote: bool,
) -> tuple[dict[str, DomainSpec], list[dict[str, Any]], tuple[LinkSpec, ...]]:
    runtime_mode = resolve_runtime_mode(cfg)
    proc_cfg = parse_process_config(cfg)
    opencv_threads = (cfg.get("cpu_affinity") or {}).get("opencv_threads")

    if runtime_mode == "thread":
        core_resources = (
            "cameras",
            "ai",
            "canvas",
            "display",
            "uart",
            "battery",
            "sysinfo",
            "exit_check",
            "watchdog",
        )
        core_runtime = {"opencv_threads": opencv_threads} if opencv_threads else {}
        domains = {
            "core": DomainSpec(
                name="core",
                mode="in_process",
                cores=(),
                tick_delay_s=max(0.0, float(cfg.get("main_loop_delay_s", 0.005))),
                runtime=core_runtime,
                resources=core_resources,
                channels={
                    "det_results": ChannelSpec(name="det_results", kind="slot"),
                    "det_meta": ChannelSpec(name="det_meta", kind="slot", codec="json", bytes=2048),
                    "det_cmd": ChannelSpec(name="det_cmd", kind="cmd_queue"),
                },
            )
        }
        modules = [
            {"id": "zw_opencv_module", "domain": "core", "enabled": True},
            {"id": "zw_battery_module", "domain": "core", "enabled": True},
        ]
        links = (
            LinkSpec(channel="det_results", writers=("zw_opencv_module",), readers=("core",)),
            LinkSpec(channel="det_meta", writers=("zw_opencv_module",), readers=("core",)),
            LinkSpec(channel="det_cmd", writers=("core",), readers=("zw_opencv_module",)),
        )
        return domains, modules, links

    core_resources_list = ["uart", "battery", "sysinfo", "exit_check", "watchdog"]
    vision_resources_list = ["cameras", "ai", "canvas"]
    if display_remote:
        core_resources_list.append("display")
    else:
        vision_resources_list.append("display")

    vision_channels: dict[str, ChannelSpec] = {
        "det_results": ChannelSpec(name="det_results", kind="slot", codec="json", bytes=4096),
        "det_meta": ChannelSpec(name="det_meta", kind="slot", codec="json", bytes=2048),
        "det_cmd": ChannelSpec(name="det_cmd", kind="cmd_queue", maxlen=64),
        "det_events": ChannelSpec(name="det_events", kind="event_bridge"),
    }
    links_list = [
        LinkSpec(channel="det_results", writers=("zw_opencv_module",), readers=("core",)),
        LinkSpec(channel="det_meta", writers=("zw_opencv_module",), readers=("core",)),
        LinkSpec(channel="det_cmd", writers=("core",), readers=("zw_opencv_module",)),
        LinkSpec(channel="det_events", writers=("zw_opencv_module",)),
    ]
    if display_remote:
        vision_channels["preview_frm"] = ChannelSpec(
            name="preview_frm",
            kind="frame_slot",
            max_bytes=1280 * 720 * 3,
        )
        links_list[0] = LinkSpec(
            channel="det_results",
            writers=("zw_opencv_module",),
            readers=("core", "zw_desktop_panel"),
        )
        links_list.append(
            LinkSpec(
                channel="preview_frm",
                writers=("zw_opencv_module",),
                readers=("core", "zw_desktop_panel"),
            )
        )

    vision_runtime = {"opencv_threads": opencv_threads} if opencv_threads else {}
    domains = {
        "core": DomainSpec(
            name="core",
            mode="in_process",
            cores=validate_cores(proc_cfg.control_affinity, label="domain 'core'"),
            tick_delay_s=max(0.0, float(cfg.get("main_loop_delay_s", 0.005))),
            resources=tuple(core_resources_list),
        ),
        "vision": DomainSpec(
            name="vision",
            mode="process",
            cores=validate_cores(proc_cfg.vision_affinity, label="domain 'vision'"),
            critical=True,
            startup_timeout_s=proc_cfg.startup_timeout_s,
            heartbeat_timeout_s=proc_cfg.heartbeat_timeout_s,
            runtime=vision_runtime,
            resources=tuple(vision_resources_list),
            channels=vision_channels,
        ),
    }
    modules = [
        {"id": "zw_battery_module", "domain": "core", "enabled": True},
        {"id": "zw_opencv_module", "domain": "vision", "enabled": True},
    ]
    if display_remote:
        modules.append({"id": "zw_desktop_panel", "domain": "core", "enabled": True})
    return domains, modules, tuple(links_list)


def build_runtime_plan(
    cfg: Optional[dict[str, Any]],
    *,
    modules_dir: Optional[Path] = None,
    display_remote: bool = False,
) -> RuntimePlan:
    cfg_dict = dict(cfg or {})
    platform = str(cfg_dict.get("platform", "maixcam2"))

    raw_domains = cfg_dict.get("domains")
    if raw_domains is None:
        domains, raw_modules, links = _legacy_to_domains(cfg_dict, display_remote)
        if cfg_dict.get("modules") is not None:
            raw_modules = list(cfg_dict.get("modules") or [])
        if cfg_dict.get("links") is not None:
            links = _parse_links(cfg_dict.get("links"))
    else:
        if not isinstance(raw_domains, Mapping):
            raise ValueError("Invalid 'domains' section: expected mapping")
        domains = {}
        for dname, draw in raw_domains.items():
            if not isinstance(draw, Mapping):
                raise ValueError(f"Domain '{dname}' config must be a mapping")
            domains[str(dname)] = _parse_domain_spec(str(dname), draw, platform)
        if "core" not in domains:
            domains["core"] = DomainSpec(name="core", mode="in_process")
        raw_modules = list(cfg_dict.get("modules") or [])
        links = _parse_links(cfg_dict.get("links"))

    validate_domain_resources({name: spec.resources for name, spec in domains.items()})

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
        validate_module_resources(desc, target_domain, domains[target_domain].resources)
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
