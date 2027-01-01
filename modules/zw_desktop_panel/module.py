from __future__ import annotations

import importlib
from typing import Any, Optional

from framework.hal.interface.frame import frame_for_display
from framework.hal.interface.sink import SinkGroup
from framework.hal.sink import MaixLcdSink
from framework.runtime.channels import ChannelRegistry
from framework.runtime.descriptor import DomainContext
from framework.ui import hud
from utils.log_util import log_print


def _default_pipeline_id(cfg: dict[str, Any]) -> str:
    cameras = (cfg or {}).get("cameras") or []
    return str(cameras[0].get("camera_id", "main")) if cameras else "main"


def _create_panel(machine: Any, cfg: dict[str, Any]) -> Any:
    platform = getattr(machine, "platform", "maixcam2")
    target = f"framework.hal.platforms.{platform}"
    try:
        platform_mod = importlib.import_module(target)
    except ModuleNotFoundError as exc:
        if exc.name == target:
            return None
        raise
    factory = getattr(platform_mod, "create_panel", None)
    if not callable(factory):
        return None
    disp = cfg.get("display")
    if disp is None:
        disp = {}
    elif not isinstance(disp, dict):
        raise ValueError(f"Invalid 'display' config: expected mapping, got {type(disp).__name__}")
    interval_ms = disp.get("interval_ms")
    if interval_ms is None:
        interval_ms = cfg.get("display_show_interval_ms")
    width = int(disp.get("width", 640))
    height = int(disp.get("height", 480))
    scale = int(disp.get("scale", 2))
    title = str(disp.get("title", "Zulu-Walker"))
    headless = bool(disp.get("headless", False))
    layout_name = str(disp.get("layout", "desktop"))
    try:
        panel = factory(
            width=width,
            height=height,
            scale=scale,
            title=title,
            headless=headless,
            interval_ms=interval_ms,
            layout_name=layout_name,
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


def _camera_frame(machine: Any, vm: Any, pipeline_id: str) -> Any:
    getter = getattr(vm, "get_pipeline", None) if vm is not None else None
    pipeline = getter(pipeline_id) if callable(getter) else None
    camera = getattr(pipeline, "camera", None)
    if camera is None:
        hub = getattr(machine, "camera_hub", None)
        camera = hub.get(pipeline_id) if hub is not None else None
    if camera is None:
        return None
    return frame_for_display(camera)


def _hits_of(detections: Any, labels: list[str]) -> list[hud.Hit]:
    hits: list[hud.Hit] = []
    for det in detections or []:
        class_id = int(getattr(det, "class_id", 0))
        label = str(getattr(det, "label", "") or "")
        if not label:
            label = labels[class_id] if 0 <= class_id < len(labels) else str(class_id)
        score = float(getattr(det, "score", 0.0))
        hits.append(
            hud.Hit(
                x=int(det.x),
                y=int(det.y),
                w=int(det.w),
                h=int(det.h),
                text=f"{label}:{score:.2f}",
            )
        )
    return hits


def _panel_fingerprint(machine: Any, vm: Any, cfg: dict[str, Any]) -> tuple[Any, ...]:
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


def _panel_content(machine: Any, vm: Any, cfg: dict[str, Any]) -> tuple[Any, list[hud.Hit], hud.HudState]:
    cfg = cfg or {}
    results = vm.get_all_results() if vm is not None else {}
    pipeline_id = next(iter(results), None) or _default_pipeline_id(cfg)

    ai_result = (results.get(pipeline_id) or {}).get("ai_inference")
    detections: list[Any] = []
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


class ChannelPanelFeed:
    def __init__(
        self,
        results_ch: Any,
        frame_ch: Optional[Any],
        machine: Any,
        cfg: dict[str, Any],
        *,
        meta_ch: Optional[Any] = None,
    ) -> None:
        from modules.zw_opencv_module.ipc_codec import DetectionCodec

        results_ch.bind_codec(DetectionCodec())
        self._results_ch = results_ch
        self._meta_ch = meta_ch
        self._frame_ch = frame_ch
        self._machine = machine
        self._cfg = cfg or {}
        self._seen_seq = 0
        self._seen_meta_seq = 0
        self._seen_frame_seq = 0

        results_ch.bind_codec(DetectionCodec())
        self._results_ch = results_ch
        self._meta_ch = meta_ch
        self._frame_ch = frame_ch
        self._machine = machine
        self._cfg = cfg or {}
        self._seen_seq = 0
        self._seen_meta_seq = 0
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
        if self._meta_ch is not None:
            msnap = self._meta_ch.read(self._seen_meta_seq)
            if msnap is not None:
                self._seen_meta_seq = msnap.seq
                if isinstance(msnap.value, dict):
                    self._meta.update(msnap.value)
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

    def fingerprint(self) -> tuple[Any, ...]:
        self.refresh()
        p = self._last_payload
        alert = getattr(p, "error_code", "") if (p is not None and not getattr(p, "success", True)) else ""
        ai_ok = bool(getattr(p, "ai_ok", False)) if p is not None else False
        return (self._frame_serial, self._results_gen, alert, ai_ok, self._seen_meta_seq)

    def content(self) -> tuple[Any, list[hud.Hit], hud.HudState]:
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


class DesktopPanelModule:
    def __init__(self, *, panel: Any = None, vision_manager: Any = None) -> None:
        self._injected_panel = panel
        self._vm = vision_manager
        self._panel: Any = None
        self._feed: Optional[ChannelPanelFeed] = None
        self._sinks: Optional[SinkGroup] = None
        self._machine: Any = None
        self._cfg: dict[str, Any] = {}
        self._channels: ChannelRegistry = ChannelRegistry()

    @property
    def exit_requested(self) -> bool:
        return bool(self._panel is not None and getattr(self._panel, "exit_requested", False))

    def set_vision_manager(self, vision_manager: Any) -> None:
        self._vm = vision_manager
        if self._vm is not None:
            interval_ms = self._cfg.get("display_show_interval_ms")
            self._vm.set_render_enabled(
                bool(self._cfg.get("display_enabled", True)) and self._panel is None
            )
            self._vm.set_display_cadence_ms(interval_ms)
            self._feed = None

    def setup(self, ctx: DomainContext) -> None:
        self._machine = ctx.machine
        self._cfg = dict(ctx.config or {})
        interval_ms = self._cfg.get("display_show_interval_ms")
        self._panel = (
            self._injected_panel
            if self._injected_panel is not None
            else _create_panel(ctx.machine, self._cfg)
        )
        self._sinks = SinkGroup()
        if self._panel is None and getattr(ctx.machine, "display", None) is not None:
            self._sinks.add(MaixLcdSink(ctx.machine.display, interval_ms=interval_ms))

        if self._vm is not None:
            self._vm.set_render_enabled(
                bool(self._cfg.get("display_enabled", True)) and self._panel is None
            )
            self._vm.set_display_cadence_ms(interval_ms)

        self._channels = ctx.channels

    def start(self) -> None:
        if self._panel is not None and self._vm is None and "det_results" in self._channels:
            self._feed = ChannelPanelFeed(
                self._channels.slot_reader("det_results"),
                self._channels.frame_reader("preview_frm") if "preview_frm" in self._channels else None,
                self._machine,
                self._cfg,
                meta_ch=self._channels.slot_reader("det_meta") if "det_meta" in self._channels else None,
            )

    def start(self) -> None:
        if self._panel is not None and self._vm is None and "det_results" in self._channels:
            self._feed = ChannelPanelFeed(
                self._channels.slot_reader("det_results"),
                self._channels.frame_reader("preview_frm") if "preview_frm" in self._channels else None,
                self._machine,
                self._cfg,
            )

    def step(self) -> bool:
        if self._panel is not None:
            needs = getattr(self._panel, "needs_compose", None)
            if self._feed is not None:
                if callable(needs):
                    key = self._feed.fingerprint()
                    if needs(key):
                        frame, hits, state = self._feed.content()
                        self._panel.compose(frame, hits, state, state_key=key)
                        self._panel.present()
                else:
                    self._feed.refresh()
                    frame, hits, state = self._feed.content()
                    self._panel.compose(frame, hits, state)
                    self._panel.present()
                self._panel.pump()
                return True

            if callable(needs):
                key = _panel_fingerprint(self._machine, self._vm, self._cfg)
                if needs(key):
                    frame, hits, state = _panel_content(self._machine, self._vm, self._cfg)
                    self._panel.compose(frame, hits, state, state_key=key)
                    self._panel.present()
            else:
                frame, hits, state = _panel_content(self._machine, self._vm, self._cfg)
                self._panel.compose(frame, hits, state)
                self._panel.present()
            self._panel.pump()
            return True

        if self._sinks is not None:
            composed = self._vm.get_composed() if self._vm is not None else None
            if composed is not None:
                self._sinks.push(composed)
            self._sinks.flush()
        return False

    def stop(self) -> None:
        if self._panel is not None and self._injected_panel is None:
            close_fn = getattr(self._panel, "close", None)
            if callable(close_fn):
                close_fn()
        self._panel = None
        self._feed = None
        self._sinks = None
        self._vm = None
        self._machine = None
        self._channels = ChannelRegistry()


def build_panel_tick(
    machine: Any,
    cfg: Optional[dict[str, Any]] = None,
    *,
    panel: Any = None,
    vision_manager: Any = None,
    channels: Optional[ChannelRegistry] = None,
):
    mod = DesktopPanelModule(panel=panel, vision_manager=vision_manager)
    mod.setup(
        DomainContext(
            domain_name="core",
            machine=machine,
            config=dict(cfg or {}),
            channels=channels if channels is not None else ChannelRegistry(),
        )
    )
    mod.start()
    return mod.step
