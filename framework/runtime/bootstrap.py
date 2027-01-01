from __future__ import annotations

from contextlib import ExitStack
import importlib
import os
import signal
import time
from typing import Any, Callable, Optional

import yaml

from framework.event_bus import EventBus
from framework.hal.machine import Machine
from framework.runtime.config import build_runtime_plan
from framework.runtime.channels import ChannelRegistry
from framework.runtime.descriptor import DomainContext
from framework.runtime.loader import discover_module_descriptor
from framework.runtime.runner import DomainRunner
from framework.runtime.supervisor import DomainSupervisor
from utils.cpu_affinity import bind_cores
from utils.debug_console import DebugConsole
from utils.log_util import (
    log_print,
    perf_detail_enabled,
    perf_enabled,
    perf_interval_s,
    set_perf_gate,
    set_perf_interval,
    set_perf_log,
    start_log_writer,
    stop_log_writer,
)


def _import_platform_module(platform: str) -> Any:
    target = f"framework.hal.platforms.{platform}"
    try:
        return importlib.import_module(target)
    except ModuleNotFoundError as exc:
        if exc.name == target:
            return None
        raise


def _make_wdt_feed(platform: str) -> Callable[[], None]:
    platform_mod = _import_platform_module(platform)
    create_watchdog = getattr(platform_mod, "create_watchdog", None) if platform_mod is not None else None
    wdt = create_watchdog() if callable(create_watchdog) else None
    if wdt is None:
        noop = lambda: None
        noop.disable = lambda: None
        return noop

    last = [0.0]

    def _feed() -> None:
        now = time.monotonic()
        if now - last[0] < 1.0:
            return
        last[0] = now
        wdt.feed()

    wdt.feed()
    last[0] = time.monotonic()
    _feed.disable = wdt.disable
    return _feed


def _apply_observability(cfg: dict[str, Any]) -> None:
    obs = cfg.get("observability") or {}
    perf = cfg.get("perf_log")
    if isinstance(perf, bool):
        set_perf_log(enabled=perf)
    if isinstance(obs, dict):
        set_perf_gate(perf=obs.get("perf"), detail=obs.get("perf_detail"))
        set_perf_interval(obs.get("perf_interval_s"))
    log_print(
        f"[PERFLOG] perf={'ON' if perf_enabled() else 'OFF'} "
        f"detail={'ON' if perf_detail_enabled() else 'OFF'} "
        f"window={perf_interval_s():.1f}s"
    )


def _has_desktop_panel(platform: str) -> bool:
    platform_mod = _import_platform_module(platform)
    return platform_mod is not None and callable(getattr(platform_mod, "create_panel", None))


def _install_signal_handlers(stack: ExitStack, stop_flag: list[bool]) -> None:
    def _on_signal(_signum: int, _frame: Any) -> None:
        stop_flag[0] = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            prev = signal.signal(sig, _on_signal)
            stack.callback(signal.signal, sig, prev)
        except (ValueError, OSError, AttributeError):
            pass


def run_application(config_path: Optional[str] = None) -> None:
    cfg_file = config_path or os.environ.get("ZWULU_CONFIG", "project_config.yaml")
    with open(cfg_file, encoding="utf-8") as f:
        cfg: dict[str, Any] = yaml.safe_load(f) or {}

    platform = str(cfg.get("platform", "maixcam2"))
    has_panel = _has_desktop_panel(platform)
    display_remote = has_panel and bool(cfg.get("display_enabled", True))
    plan = build_runtime_plan(cfg, display_remote=display_remote)
    core_spec = plan.domains["core"]

    DebugConsole.set_global_enabled(cfg.get("debug_console_enabled", True))

    with ExitStack() as stack:
        start_log_writer()
        stack.callback(stop_log_writer)
        _apply_observability(cfg)

        raw_wdt_feed = _make_wdt_feed(platform)
        wdt_target = [raw_wdt_feed]

        def wdt_feed() -> None:
            wdt_target[0]()

        wdt_feed.disable = getattr(raw_wdt_feed, "disable", lambda: None)
        stack.callback(wdt_feed.disable)
        wdt_feed()

        if core_spec.cores:
            bind_cores(core_spec.cores, "domain:core")

        machine = Machine.create_for_domain(
            cfg_file,
            resources=core_spec.resources,
            cfg=cfg,
        )
        stack.callback(machine.close)
        wdt_feed()

        stop_flag = [False]
        _install_signal_handlers(stack, stop_flag)

        bus = EventBus()
        supervisor = DomainSupervisor(
            plan,
            config_path=cfg_file,
            event_bus=bus,
            wdt_feed=raw_wdt_feed,
        )
        stack.callback(supervisor.stop_all)
        supervisor.start_all(wdt_feed=raw_wdt_feed)

        core_descriptors = list(plan.modules_by_domain.get("core", []))
        if display_remote and "display" in core_spec.resources and all(
            d.name != "zw_desktop_panel" for d in core_descriptors
        ):
            core_descriptors.append(discover_module_descriptor("zw_desktop_panel"))

        core_runner = DomainRunner(core_spec, core_descriptors)
        stack.callback(core_runner.stop)

        core_registry = supervisor.registry_for("core")
        core_ctx = DomainContext(
            domain_name="core",
            machine=machine,
            event_bus=bus,
            config=cfg,
            runtime=dict(core_spec.runtime),
            channels=core_registry,
            wdt_feed=wdt_feed,
        )

        core_runner.setup(core_ctx, channel_resolver=supervisor.registry_for)

        panel_mod = core_runner.modules.get("zw_desktop_panel")
        vision_mod = core_runner.modules.get("zw_opencv_module")
        if panel_mod is not None and vision_mod is not None:
            getter = getattr(vision_mod, "get_vision_manager", None)
            setter = getattr(panel_mod, "set_vision_manager", None)
            if callable(getter) and callable(setter):
                setter(getter())

        core_runner.start()

        platform_exit = getattr(machine, "exit_check", None)

        def _should_stop() -> bool:
            if stop_flag[0] or supervisor.fatal_error is not None:
                return True
            if panel_mod is not None and getattr(panel_mod, "exit_requested", False):
                return True
            return bool(platform_exit()) if callable(platform_exit) else False

        def _gated_wdt_feed() -> None:
            if supervisor.fatal_error is None and supervisor.all_healthy():
                raw_wdt_feed()

        wdt_target[0] = _gated_wdt_feed

        try:
            core_runner.run_loop(
                should_stop=_should_stop,
                on_tick=supervisor.poll,
                wdt_feed=wdt_feed,
                fixed_sleep_s=None if core_spec.tick_hz is not None else core_spec.tick_delay_s,
            )
        except KeyboardInterrupt:
            pass
        if supervisor.fatal_error is not None:
            raise RuntimeError(supervisor.fatal_error)
