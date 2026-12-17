"""Application skeleton and entry point.

Startup rules:
1. Construct and feed the watchdog before any slow step; feed between steps.
2. Inject platform capabilities into objects created before ``Machine.create_for_domain``
   through setters, never their constructors.
3. Domain placement (``in_process`` / ``thread`` / ``process``) and HAL ownership are
   driven declaratively by ``project_config.yaml`` via ``build_runtime_plan``.
"""

from __future__ import annotations

import importlib
from typing import Any, Optional


def _make_wdt_feed(platform: str = "maixcam2"):
    """Build a 1 Hz-throttled watchdog feed, or a no-op where unsupported."""
    try:
        platform_mod = importlib.import_module(f"framework.hal.platforms.{platform}")
        create_watchdog = getattr(platform_mod, "create_watchdog", None)
        wdt = create_watchdog() if callable(create_watchdog) else None
    except Exception:
        wdt = None
    if wdt is None:
        noop = lambda: None
        noop.disable = lambda: None
        return noop

    import time

    last = [0.0]
    fails = [0]

    def _feed():
        now = time.monotonic()
        if now - last[0] < 1.0:
            return
        last[0] = now
        try:
            wdt.feed()
        except Exception as e:
            fails[0] += 1
            print(f"[WDT] feed FAIL x{fails[0]}: {e}")

    try:
        wdt.feed()
        last[0] = time.monotonic()
    except Exception:
        pass
    _feed.disable = wdt.disable
    return _feed


def _apply_observability(cfg: dict) -> None:
    """Apply ``observability`` / ``perf_log`` config to the log gates."""
    from utils import log_util

    obs = cfg.get("observability") or {}
    perf = cfg.get("perf_log")
    if isinstance(perf, bool):
        log_util.set_perf_log(enabled=perf)
    if isinstance(obs, dict):
        log_util.set_perf_gate(
            perf=obs.get("perf"),
            detail=obs.get("perf_detail"),
        )
        log_util.set_perf_interval(obs.get("perf_interval_s"))
    log_util.log_print(
        f"[PERFLOG] perf={'ON' if log_util.perf_enabled() else 'OFF'} "
        f"detail={'ON' if log_util.perf_detail_enabled() else 'OFF'} "
        f"window={log_util.perf_interval_s():.1f}s"
    )


def _vision_manager_of(manager):
    """Return the vision manager exposed by the perception module, or None."""
    mod = manager.modules.get("zw_opencv_module")
    if mod is None:
        return None
    getter = getattr(mod, "get_vision_manager", None)
    return getter() if callable(getter) else None


def _has_desktop_panel(platform: str) -> bool:
    try:
        platform_mod = importlib.import_module(f"framework.hal.platforms.{platform}")
        return callable(getattr(platform_mod, "create_panel", None))
    except Exception:
        return False


def _panel_of(machine, cfg: dict):
    """The desktop panel, when the platform offers one."""
    from utils.log_util import log_print

    platform = getattr(machine, "platform", "maixcam2")
    try:
        platform_mod = importlib.import_module(f"framework.hal.platforms.{platform}")
    except Exception:
        return None
    factory = getattr(platform_mod, "create_panel", None)
    if not callable(factory):
        return None
    disp = cfg.get("display") or {}
    if not isinstance(disp, dict):
        disp = {}
    interval_ms = disp.get("interval_ms")
    if interval_ms is None:
        interval_ms = cfg.get("display_show_interval_ms")
    try:
        panel = factory(
            width=int(disp.get("width", 640)),
            height=int(disp.get("height", 480)),
            scale=int(disp.get("scale", 2)),
            title=str(disp.get("title", "Zulu-Walker")),
            headless=bool(disp.get("headless", False)),
            interval_ms=interval_ms,
            layout_name=str(disp.get("layout", "desktop")),
        )
    except Exception as exc:
        log_print(f"[Panel] desktop panel creation failed: {exc}")
        return None
    if panel is not None:
        size = panel.size
        log_print(f"[Panel] desktop panel {size[0]}x{size[1]} ready")
    else:
        log_print("[Panel] no desktop window available (headless host)")
    return panel


def _camera_frame(machine, vm, pipeline_id: str):
    """The newest camera frame, without touching the inference queue."""
    from framework.hal.interface.frame import frame_for_display

    getter = getattr(vm, "get_pipeline", None) if vm is not None else None
    pipeline = getter(pipeline_id) if callable(getter) else None
    camera = getattr(pipeline, "camera", None)
    if camera is None:
        hub = getattr(machine, "camera_hub", None)
        camera = hub.get(pipeline_id) if hub is not None else None
    if camera is None:
        return None
    return frame_for_display(camera)


def _hits_of(detections, labels):
    """The detection boxes as HUD hits, in frame pixels."""
    from framework.ui import hud

    hits = []
    for det in detections or []:
        class_id = int(getattr(det, "class_id", 0))
        label = str(getattr(det, "label", "") or "")
        if not label:
            label = labels[class_id] if 0 <= class_id < len(labels) else str(class_id)
        score = float(getattr(det, "score", 0.0))
        hits.append(
            hud.Hit(
                x=int(det.x), y=int(det.y),
                w=int(det.w), h=int(det.h),
                text=f"{label}:{score:.2f}",
            )
        )
    return hits


def _default_pipeline_id(cfg: dict) -> str:
    cameras = (cfg or {}).get("cameras") or []
    return str(cameras[0].get("camera_id", "main")) if cameras else "main"


def _panel_fingerprint(machine, vm, cfg: dict) -> tuple:
    """Cheap state fingerprint checked before allocating Hit / HudState."""
    pipeline_id = _default_pipeline_id(cfg)
    getter = getattr(vm, "get_pipeline", None) if vm is not None else None
    pipeline = getter(pipeline_id) if callable(getter) else None
    camera = getattr(pipeline, "camera", None)
    if camera is None:
        hub = getattr(machine, "camera_hub", None)
        camera = hub.get(pipeline_id) if hub is not None else None
    frame_serial = getattr(camera, "frame_serial", None) if camera is not None else None
    ai = getattr(machine, "ai", None) or vm
    link_ok = bool(getattr(ai, "loaded", False)) if ai is not None else False
    results_gen = getattr(vm, "results_gen", None) if vm is not None else None
    alert = ""
    if vm is not None and results_gen is None:
        results = vm.get_all_results()
        pid = next(iter(results), pipeline_id)
        ai_res = (results.get(pid) or {}).get("ai_inference")
        alert = getattr(ai_res, "error_code", "") or ""
        results_gen = id(ai_res)
    elif pipeline is not None:
        ai_res = pipeline.last_results.get("ai_inference")
        if ai_res is not None and not getattr(ai_res, "success", False):
            alert = getattr(ai_res, "error_code", "") or ""
    return (frame_serial, results_gen, alert, link_ok)


def _panel_content(machine, vm, cfg: dict):
    """The camera frame, the frame-space boxes and the HUD content."""
    from framework.ui import hud

    cfg = cfg or {}
    results = vm.get_all_results() if vm is not None else {}
    pipeline_id = next(iter(results), None)
    if pipeline_id is None:
        pipeline_id = _default_pipeline_id(cfg)

    ai_result = (results.get(pipeline_id) or {}).get("ai_inference")
    detections = []
    error_code = ""
    if ai_result is not None:
        if getattr(ai_result, "success", False):
            detections = (ai_result.result_data or {}).get("detections", []) or []
        else:
            error_code = getattr(ai_result, "error_code", "") or ""

    ai = getattr(machine, "ai", None) or vm
    labels = (getattr(ai, "labels", None) or []) if ai is not None else []
    engine = str(getattr(ai, "engine_id", "") or "ai") if ai is not None else "ai"
    model = str(getattr(ai, "active_model", "") or "") if ai is not None else ""
    fps = vm.get_pipeline_fps(pipeline_id) if vm is not None else 0.0
    loaded = bool(getattr(ai, "loaded", False)) if ai is not None else False

    state = hud.HudState(
        mode="DESKTOP",
        link_ok=loaded,
        found=bool(detections),
        fps=fps,
        line2=f"{engine} {model} | det {len(detections)}".strip(),
        hits=_hits_of(detections, labels),
        alert=error_code,
    )
    return _camera_frame(machine, vm, pipeline_id), state.hits, state


class _ChannelPanelFeed:
    """Adapter reading ``det_results`` and ``preview_frm`` channels for the desktop panel."""

    def __init__(self, results_ch: Any, frame_ch: Optional[Any], machine: Any, cfg: dict) -> None:
        if hasattr(results_ch, "bind_codec"):
            from modules.zw_opencv_module.ipc_codec import DetectionCodec

            results_ch.bind_codec(DetectionCodec())
        self._results_ch = results_ch
        self._frame_ch = frame_ch
        self._machine = machine
        self._cfg = cfg or {}
        self._seen_seq = 0
        self._seen_frame_seq = 0
        self._results_gen = 0
        self._last_payload: Any = None
        self._last_frame: Any = None
        self._frame_serial = 0
        self._meta: dict[str, Any] = {
            "labels": [],
            "engine_id": "ai",
            "active_model": "",
            "pipeline_id": _default_pipeline_id(self._cfg),
        }

    def refresh(self) -> None:
        snap = self._results_ch.read(self._seen_seq)
        if snap is not None:
            self._seen_seq = snap.seq
            payload = snap.value
            self._last_payload = payload
            if getattr(payload, "fresh", False) or self._results_gen == 0:
                self._results_gen += 1
            self._frame_serial = int(getattr(payload, "frame_serial", self._frame_serial))
            meta = (getattr(payload, "extra", None) or {}).get("_meta")
            if isinstance(meta, dict):
                self._meta.update(meta)
        if self._frame_ch is not None:
            f_out = self._frame_ch.read_frame(self._seen_frame_seq)
            if f_out is not None:
                fseq, fserial, frame = f_out
                self._seen_frame_seq = fseq
                self._frame_serial = fserial
                self._last_frame = frame

    def fingerprint(self) -> tuple:
        self.refresh()
        p = self._last_payload
        alert = getattr(p, "error_code", "") if (p is not None and not getattr(p, "success", True)) else ""
        ai_ok = bool(getattr(p, "ai_ok", False)) if p is not None else False
        return (self._frame_serial, self._results_gen, alert, ai_ok)

    def content(self):
        from framework.ui import hud

        p = self._last_payload
        dets = getattr(p, "detections", ()) if (p is not None and getattr(p, "success", True)) else ()
        error_code = getattr(p, "error_code", "") if (p is not None and not getattr(p, "success", True)) else ""
        labels = self._meta.get("labels", [])
        engine = str(self._meta.get("engine_id") or "ai")
        model = str(self._meta.get("active_model") or "")
        fps = float(getattr(p, "fps", 0.0)) if p is not None else 0.0
        loaded = bool(getattr(p, "ai_ok", False)) if p is not None else False

        frame = self._last_frame
        if frame is None:
            frame = _camera_frame(self._machine, None, str(self._meta.get("pipeline_id", "main")))

        state = hud.HudState(
            mode="DESKTOP",
            link_ok=loaded,
            found=bool(dets),
            fps=fps,
            line2=f"{engine} {model} | det {len(dets)}".strip(),
            hits=_hits_of(dets, labels),
            alert=error_code,
        )
        return frame, state.hits, state


def _exit_check(machine, panel, stop_flag=None):
    """Stop the main loop when the platform, panel, or termination signal says so."""
    platform_check = getattr(machine, "exit_check", None)

    def check() -> bool:
        if stop_flag is not None and stop_flag[0]:
            return True
        if panel is not None and panel.exit_requested:
            return True
        if callable(platform_check):
            try:
                return bool(platform_check())
            except Exception:
                return False
        return False

    return check


def _build_tick(manager, machine, cfg: dict = None, panel=None, channels: Optional[dict] = None):
    """Build a per-tick callback that pumps the desktop panel or local LCD sinks."""
    from framework.hal.interface.sink import SinkGroup
    from framework.hal.sink import MaixLcdSink

    cfg = cfg or {}
    interval_ms = cfg.get("display_show_interval_ms")
    sinks = SinkGroup()
    if panel is None and getattr(machine, "display", None) is not None:
        sinks.add(MaixLcdSink(machine.display, interval_ms=interval_ms))

    vm = _vision_manager_of(manager)
    if vm is not None:
        vm.set_render_enabled(bool(cfg.get("display_enabled", True)) and panel is None)
        vm.set_display_cadence_ms(interval_ms)

    feed: Optional[_ChannelPanelFeed] = None
    if panel is not None and channels and "det_results" in channels and vm is None:
        feed = _ChannelPanelFeed(
            channels["det_results"],
            channels.get("preview_frm"),
            machine,
            cfg,
        )

    def tick() -> None:
        if panel is not None:
            needs = getattr(panel, "needs_compose", None)
            if feed is not None:
                if callable(needs):
                    key = feed.fingerprint()
                    if needs(key):
                        frame, hits, state = feed.content()
                        panel.compose(frame, hits, state, state_key=key)
                        panel.present()
                else:
                    feed.refresh()
                    frame, hits, state = feed.content()
                    panel.compose(frame, hits, state)
                    panel.present()
                panel.pump()
                return

            if callable(needs):
                key = _panel_fingerprint(machine, vm, cfg)
                if needs(key):
                    frame, hits, state = _panel_content(machine, vm, cfg)
                    panel.compose(frame, hits, state, state_key=key)
                    panel.present()
            else:
                frame, hits, state = _panel_content(machine, vm, cfg)
                panel.compose(frame, hits, state)
                panel.present()
            panel.pump()
            return

        composed = vm.get_composed() if vm else None
        if composed is not None:
            sinks.push(composed)
        sinks.flush()

    return tick


def main() -> None:
    import os
    import signal

    import yaml

    from framework.event_bus import EventBus
    from framework.hal.machine import Machine
    from framework.module_manager import ModuleManager
    from framework.runtime import DomainContext, DomainSupervisor, build_runtime_plan
    from utils.cpu_affinity import bind_cores
    from utils.debug_console import DebugConsole
    from utils.log_util import start_log_writer, stop_log_writer

    config_path = os.environ.get("ZWULU_CONFIG", "project_config.yaml")
    try:
        with open(config_path) as f:
            cfg = yaml.safe_load(f) or {}
    except Exception:
        cfg = {}

    platform = str(cfg.get("platform", "maixcam2"))
    display_remote = _has_desktop_panel(platform) and bool(cfg.get("display_enabled", True))
    plan = build_runtime_plan(cfg, condition_flags={"display_remote": display_remote})
    core_spec = plan.domains["core"]

    DebugConsole.set_global_enabled(cfg.get("debug_console_enabled", True))
    start_log_writer()
    _apply_observability(cfg)

    raw_wdt_feed = _make_wdt_feed(platform)
    wdt_target = [raw_wdt_feed]

    def wdt_feed() -> None:
        wdt_target[0]()

    wdt_feed.disable = getattr(raw_wdt_feed, "disable", lambda: None)  # type: ignore[attr-defined]
    wdt_feed()

    if core_spec.cores:
        bind_cores(core_spec.cores, "domain:core")

    machine = Machine.create_for_domain(
        config_path,
        resources=core_spec.resources,
        cfg=cfg,
    )
    wdt_feed()

    panel = _panel_of(machine, cfg) if "display" in core_spec.resources else None

    stop_flag = [False]
    prev_sigterm = None
    prev_sigint = None

    def _on_signal(_signum, _frame) -> None:
        stop_flag[0] = True

    try:
        prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        prev_sigint = signal.signal(signal.SIGINT, _on_signal)
    except (ValueError, OSError, AttributeError):
        pass

    bus = EventBus()

    from app.coordinator import AppCoordinator

    coordinator = AppCoordinator(bus)
    coordinator.set_sys_info(getattr(machine, "sys_info", None))

    supervisor = DomainSupervisor(
        plan,
        config_path=config_path,
        event_bus=bus,
        wdt_feed=raw_wdt_feed,
    )

    loop_cfg = dict(cfg)
    loop_cfg.setdefault("main_loop_delay_s", core_spec.tick_delay_s)

    manager = ModuleManager(
        machine,
        event_bus=bus,
        wdt_feed=wdt_feed,
        exit_check=_exit_check(machine, panel, stop_flag),
        config=loop_cfg,
    )

    try:
        supervisor.start_all(wdt_feed=raw_wdt_feed)

        core_ctx = DomainContext(
            domain_name="core",
            machine=machine,
            event_bus=bus,
            config=cfg,
            runtime=dict(core_spec.runtime),
            channels=supervisor.core_channels,
            wdt_feed=wdt_feed,
        )
        for desc in plan.modules_by_domain.get("core", []):
            manager.load_runtime_module(desc, core_ctx)

        def _gated_wdt_feed() -> None:
            if supervisor.all_healthy():
                raw_wdt_feed()

        wdt_target[0] = _gated_wdt_feed

        manager.run_main_loop(
            coordinator=coordinator,
            tick_callback=lambda _coord: supervisor.poll(),
            display_callback=_build_tick(
                manager,
                machine,
                cfg,
                panel,
                channels=supervisor.core_channels,
            ),
        )
    finally:
        if prev_sigterm is not None:
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
            except (ValueError, OSError):
                pass
        if prev_sigint is not None:
            try:
                signal.signal(signal.SIGINT, prev_sigint)
            except (ValueError, OSError):
                pass
        supervisor.stop_all()
        if panel is not None:
            panel.close()
        stop_log_writer()


if __name__ == "__main__":
    main()
