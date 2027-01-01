from __future__ import annotations

import os
import time
from typing import Any, Optional

from framework.hal.interface.frame import frame_for_display
from framework.hal.interface.sink import SinkGroup
from framework.hal.sink import MaixLcdSink
from framework.runtime.descriptor import DomainContext
from modules.zw_opencv_module.ipc_codec import DetectionCodec, DetectionPayload


def _extract_ai_meta(machine: Any) -> dict[str, Any]:
    mm = getattr(machine, "model_manager", None)
    if mm is not None and mm.active_meta is not None:
        meta = mm.active_meta
        return {
            "ai_ok": True,
            "labels": list(meta.labels),
            "engine_id": meta.backend,
            "active_model": meta.name,
        }
    ai = getattr(machine, "ai", None)
    if ai is not None:
        return {
            "ai_ok": bool(getattr(ai, "loaded", False)),
            "labels": list(getattr(ai, "labels", ()) or ()),
            "engine_id": str(getattr(ai, "engine_id", "") or "ai"),
            "active_model": str(getattr(ai, "active_model", "") or ""),
        }
    return {"ai_ok": False, "labels": [], "engine_id": "ai", "active_model": ""}


class PerceptionModule:
    """RuntimeModule wrapper managing VisionManager and perception channels inside a domain."""

    def __init__(self) -> None:
        self._vm: Optional[Any] = None
        self._ctx: Optional[DomainContext] = None
        self._sinks: Optional[SinkGroup] = None
        self._results_ch: Optional[Any] = None
        self._meta_ch: Optional[Any] = None
        self._frame_ch: Optional[Any] = None
        self._cmd_ch: Optional[Any] = None
        self._primary_pid: str = "main"
        self._cadence_ms: Optional[float] = None
        self._frame_interval_s: float = 0.033
        self._last_frame_serial: int = -1
        self._last_frame_at: float = 0.0
        self._last_pub_ns: int = 0
        self._meta_cache: dict[str, Any] = {}

    def setup(self, ctx: DomainContext) -> None:
        from modules.zw_opencv_module import configure_opencv_threads
        from modules.zw_opencv_module.vision_manager import VisionManager

        self._ctx = ctx
        cfg = ctx.config if isinstance(ctx.config, dict) else {}
        threads = ctx.runtime.get("opencv_threads")
        if threads is None:
            threads = (cfg.get("cpu_affinity") or {}).get("opencv_threads")
        configure_opencv_threads(threads)

        disp = cfg.get("display") or {}
        cadence_ms = (
            disp.get("interval_ms")
            if isinstance(disp, dict) and disp.get("interval_ms") is not None
            else cfg.get("display_show_interval_ms")
        )
        self._cadence_ms = float(cadence_ms) if cadence_ms is not None else None
        self._frame_interval_s = (
            max(0.0, self._cadence_ms / 1000.0) if self._cadence_ms else 0.033
        )
        layout_name = str(disp.get("layout", "device")) if isinstance(disp, dict) else "device"

        cameras = cfg.get("cameras") or []
        if cameras:
            self._primary_pid = str(cameras[0].get("camera_id", "main"))

        config_path = os.path.join(
            os.path.dirname(__file__), "config", "vision_config.yaml"
        )
        self._vm = VisionManager(
            camera_hub=ctx.machine.camera_hub,
            config_path=config_path,
            ai=getattr(ctx.machine, "ai", None),
            model_manager=getattr(ctx.machine, "model_manager", None),
            layout_name=layout_name,
            canvas_factory=getattr(ctx.machine, "canvas_factory", None),
        )
        if ctx.event_bus is not None:
            self._vm.set_event_bus(ctx.event_bus)
        if ctx.wdt_feed is not None:
            self._vm.set_wdt_feed(ctx.wdt_feed)

        self._results_ch = (
            ctx.channels.slot_writer("det_results") if "det_results" in ctx.channels else None
        )
        if self._results_ch is not None:
            self._results_ch.bind_codec(DetectionCodec())
        self._meta_ch = (
            ctx.channels.slot_writer("det_meta") if "det_meta" in ctx.channels else None
        )
        self._frame_ch = (
            ctx.channels.frame_writer("preview_frm") if "preview_frm" in ctx.channels else None
        )
        self._cmd_ch = (
            ctx.channels.cmd_receiver("det_cmd") if "det_cmd" in ctx.channels else None
        )

        self._sinks = SinkGroup()
        display_enabled = bool(cfg.get("display_enabled", True))
        if self._frame_ch is not None:
            self._vm.set_render_enabled(False)
        else:
            local_display = getattr(ctx.machine, "display", None)
            if local_display is not None:
                self._sinks.add(MaixLcdSink(local_display, interval_ms=self._cadence_ms))
                self._vm.set_render_enabled(display_enabled)
                self._vm.set_display_cadence_ms(self._cadence_ms)
            else:
                self._vm.set_render_enabled(False)

    def start(self) -> None:
        if self._vm is None:
            return
        self._vm.start(spawn_thread=False)
        pipe_ids = list(self._vm._pipelines.keys())
        if pipe_ids and self._primary_pid not in self._vm._pipelines:
            self._primary_pid = pipe_ids[0]
        if self._ctx is not None and (self._results_ch is not None or self._meta_ch is not None):
            meta = _extract_ai_meta(self._ctx.machine)
            meta["pipeline_id"] = self._primary_pid
            self._meta_cache = meta
            now_ns = time.monotonic_ns()
            if self._meta_ch is not None:
                self._meta_ch.publish(meta, hb_ns=now_ns)
            if self._results_ch is not None:
                self._results_ch.publish(
                    DetectionPayload(
                        frame_serial=0,
                        fps=0.0,
                        ai_ok=bool(meta["ai_ok"]),
                        success=True,
                        fresh=False,
                        extra={} if self._meta_ch is not None else {"_meta": meta},
                    ),
                    hb_ns=now_ns,
                )
                self._last_pub_ns = now_ns

    def _handle_commands(self) -> None:
        if self._cmd_ch is None or self._vm is None:
            return
        for cmd in self._cmd_ch.drain():
            p = cmd.payload or {}
            if cmd.kind == "ENABLE_TASK":
                self._vm.enable_task(p["pipeline_id"], p["task_name"])
            elif cmd.kind == "DISABLE_TASK":
                self._vm.disable_task(p["pipeline_id"], p["task_name"])
            elif cmd.kind == "SET_RENDER":
                if self._frame_ch is None:
                    self._vm.set_render_enabled(p.get("enabled"))
            elif cmd.kind == "SET_CADENCE":
                ms = p.get("interval_ms")
                if ms is not None:
                    self._frame_interval_s = max(0.0, float(ms) / 1000.0)
                self._vm.set_display_cadence_ms(ms)
            elif cmd.kind == "SET_PROCESSOR_TARGET":
                self._vm.set_processor_target(p["pipeline_id"], p["task_name"], p["color"])

    def step(self) -> bool:
        if self._vm is None:
            return False
        self._handle_commands()
        any_fresh = bool(self._vm.step_once())

        pipe = self._vm.get_pipeline(self._primary_pid)
        cam = getattr(pipe, "camera", None)
        frame_serial = int(getattr(cam, "frame_serial", 0) or 0)
        now_ns = time.monotonic_ns()

        if self._meta_ch is not None and self._results_ch is None:
            meta = _extract_ai_meta(self._ctx.machine) if self._ctx else {"ai_ok": False}
            meta["pipeline_id"] = self._primary_pid
            if meta != self._meta_cache:
                self._meta_cache = meta
                self._meta_ch.publish(meta, hb_ns=now_ns)

        if self._results_ch is not None and (any_fresh or (now_ns - self._last_pub_ns) >= 100_000_000):
            meta = _extract_ai_meta(self._ctx.machine) if self._ctx else {"ai_ok": False}
            meta["pipeline_id"] = self._primary_pid
            dets = ()
            success = True
            error_code = ""
            extra: dict[str, Any] = {}
            if meta != self._meta_cache:
                self._meta_cache = meta
                if self._meta_ch is not None:
                    self._meta_ch.publish(meta, hb_ns=now_ns)
                else:
                    extra["_meta"] = meta
            elif any_fresh and self._meta_ch is None:
                extra["_meta"] = meta
            if pipe is not None:
                res_map = pipe.last_results
                ai_res = res_map.get("ai_inference")
                if ai_res is not None:
                    success = bool(getattr(ai_res, "success", False))
                    if success:
                        dets = tuple((ai_res.result_data or {}).get("detections", ()) or ())
                    else:
                        error_code = str(getattr(ai_res, "error_code", "") or "")
                for k, v in res_map.items():
                    if k != "ai_inference" and v is not None and getattr(v, "success", False):
                        if isinstance(v.result_data, dict):
                            extra[k] = v.result_data
            self._results_ch.publish(
                DetectionPayload(
                    frame_serial=frame_serial,
                    fps=float(self._vm.get_pipeline_fps(self._primary_pid)),
                    ai_ok=bool(meta["ai_ok"]),
                    success=success,
                    reconnecting=bool(getattr(cam, "is_reconnecting", False)),
                    fresh=any_fresh,
                    error_code=error_code,
                    detections=dets,
                    extra=extra,
                ),
                hb_ns=now_ns,
            )
            self._last_pub_ns = now_ns

        if self._frame_ch is not None and cam is not None:
            now_mono = time.monotonic()
            if frame_serial != self._last_frame_serial and (
                self._frame_interval_s <= 0.0
                or (now_mono - self._last_frame_at) >= self._frame_interval_s
            ):
                src = frame_for_display(cam)
                if src is not None and self._frame_ch.write_frame(src, frame_serial):
                    self._last_frame_serial = frame_serial
                    self._last_frame_at = now_mono
        elif self._sinks is not None:
            composed = self._vm.get_composed()
            if composed is not None:
                self._sinks.push(composed)
            self._sinks.flush()

        return any_fresh

    def stop(self) -> None:
        if self._vm is not None:
            self._vm.release()
            self._vm = None

    def get_vision_manager(self) -> Optional[Any]:
        return self._vm
