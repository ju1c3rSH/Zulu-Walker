"""Process-mode Vision worker and Control-side IPC proxy (spawn + SeqLock SHM + Pipes)."""

from __future__ import annotations

import logging
import multiprocessing
import os
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from framework.hal.interface.ai import Detection
from framework.hal.machine import ProcessConfig, parse_process_config
from framework.ipc.vision_channel import ShmFrameSlot, ShmResultSnapshot, ShmResultSlot
from utils.cpu_affinity import bind_cores
from utils.log_util import log_print

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _RemoteResult:
    """Lightweight VisionResult view reconstructed from ShmResultSnapshot."""

    task_name: str = "ai_inference"
    result_data: Optional[dict] = None
    success: bool = False
    error_message: str = ""
    error_code: str = ""


class _RemoteCameraView:
    def __init__(self) -> None:
        self.frame_serial: int = 0
        self.last_frame: Any = None


class _RemotePipelineView:
    def __init__(self, pipeline_id: str) -> None:
        self.pipeline_id = pipeline_id
        self.camera = _RemoteCameraView()
        self.last_results: Dict[str, Any] = {}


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


def _apply_worker_observability(cfg: dict) -> None:
    from utils import log_util

    obs = cfg.get("observability")
    if isinstance(obs, dict):
        if "perf" in obs or "perf_detail" in obs:
            log_util.set_perf_gate(perf=obs.get("perf"), detail=obs.get("perf_detail"))
        if "perf_interval_s" in obs:
            log_util.set_perf_interval(obs.get("perf_interval_s"))
        return
    if "perf_log_enabled" in cfg:
        log_util.set_perf_log(bool(cfg["perf_log_enabled"]))


def _vision_worker_main(params: dict[str, Any]) -> None:
    """Entry point executed inside the spawned Vision child process."""
    import yaml

    from framework.hal.interface.frame import frame_for_display
    from framework.hal.interface.sink import SinkGroup
    from framework.hal.machine import Machine
    from framework.hal.sink import MaixLcdSink
    from modules.zw_opencv_module import configure_opencv_threads
    from modules.zw_opencv_module.vision_manager import VisionManager
    from utils.log_util import set_log_forwarder

    config_path: str = params["config_path"]
    vision_config_path: str = params["vision_config_path"]
    result_shm_name: str = params["result_shm_name"]
    frame_shm_name: Optional[str] = params.get("frame_shm_name")
    cmd_recv = params["cmd_recv"]
    evt_send = params["evt_send"]
    ppid: int = int(params["ppid"])
    vision_affinity = params.get("vision_affinity") or ()
    display_enabled: bool = bool(params.get("display_enabled", True))
    cadence_ms: Optional[float] = params.get("cadence_ms")
    layout_name: str = str(params.get("layout_name") or "device")
    primary_pid: str = str(params.get("pipeline_id") or "main")

    evt_lock = threading.Lock()
    result_shm: Optional[ShmResultSlot] = None
    frame_shm: Optional[ShmFrameSlot] = None
    vm: Optional[VisionManager] = None
    machine: Optional[Machine] = None

    def _emit(kind: str, payload: Any = None) -> None:
        with evt_lock:
            try:
                evt_send.send((kind, payload))
            except (BrokenPipeError, OSError):
                pass

    set_log_forwarder(lambda msg: _emit("LOG", msg))
    bind_cores(vision_affinity, "vision_process")

    try:
        try:
            with open(config_path) as f:
                cfg = yaml.safe_load(f) or {}
        except OSError:
            cfg = {}
        _apply_worker_observability(cfg)

        machine = Machine.create(config_path, role="vision")
        opencv_threads = (cfg.get("cpu_affinity") or {}).get("opencv_threads") if isinstance(cfg, dict) else None
        configure_opencv_threads(opencv_threads)

        result_shm = ShmResultSlot(name=result_shm_name, create=False)
        if frame_shm_name:
            frame_shm = ShmFrameSlot(name=frame_shm_name, create=False)

        vm = VisionManager(
            camera_hub=machine.camera_hub,
            config_path=vision_config_path,
            ai=machine.ai,
            model_manager=getattr(machine, "model_manager", None),
            layout_name=layout_name,
            canvas_factory=getattr(machine, "canvas_factory", None),
        )
        if frame_shm is not None:
            vm.set_render_enabled(False)
        else:
            vm.set_render_enabled(display_enabled)
            vm.set_display_cadence_ms(cadence_ms)

        sinks = SinkGroup()
        if frame_shm is None and getattr(machine, "display", None) is not None:
            sinks.add(MaixLcdSink(machine.display, interval_ms=cadence_ms))

        vm.start(spawn_thread=False)

        pipe_ids = list(vm._pipelines.keys())
        if pipe_ids and primary_pid not in vm._pipelines:
            primary_pid = pipe_ids[0]

        meta = _extract_ai_meta(machine)
        meta["pipeline_id"] = primary_pid
        result_shm.write(
            viz_hb_ns=time.monotonic_ns(),
            frame_serial=0,
            fps=0.0,
            ai_ok=bool(meta["ai_ok"]),
            success=True,
            fresh=False,
        )
        _emit("READY", meta)

        frame_interval_s = max(0.0, float(cadence_ms) / 1000.0) if cadence_ms else 0.033
        last_frame_serial = -1
        last_frame_at = 0.0
        last_hb_ns = time.monotonic_ns()

        while True:
            if os.getppid() != ppid:
                break

            shutdown = False
            while True:
                try:
                    if not cmd_recv.poll(0):
                        break
                    kind, payload = cmd_recv.recv()
                except (EOFError, BrokenPipeError, OSError):
                    shutdown = True
                    break
                if kind == "SHUTDOWN":
                    shutdown = True
                    break
                elif kind == "ENABLE_TASK":
                    pid, tname = payload
                    vm.enable_task(pid, tname)
                elif kind == "DISABLE_TASK":
                    pid, tname = payload
                    vm.disable_task(pid, tname)
                elif kind == "SET_RENDER":
                    if frame_shm is None:
                        vm.set_render_enabled(payload)
                elif kind == "SET_CADENCE":
                    if payload is not None:
                        sec = float(payload) / 1000.0
                        frame_interval_s = max(0.0, sec)
                    vm.set_display_cadence_ms(payload)
                elif kind == "SET_PROCESSOR_TARGET":
                    pid, tname, color = payload
                    vm.set_processor_target(pid, tname, color)
            if shutdown:
                break

            any_fresh = vm.step_once()
            now_ns = time.monotonic_ns()

            pipe = vm.get_pipeline(primary_pid)
            cam = getattr(pipe, "camera", None)
            frame_serial = int(getattr(cam, "frame_serial", 0) or 0)
            reconnecting = bool(getattr(cam, "is_reconnecting", False))
            fps = float(vm.get_pipeline_fps(primary_pid))

            if any_fresh or (now_ns - last_hb_ns) >= 100_000_000:
                ai_ok = bool(_extract_ai_meta(machine)["ai_ok"])
                dets: tuple[Detection, ...] = ()
                success = True
                error_code = ""
                extra: dict[str, Any] = {}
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
                result_shm.write(
                    viz_hb_ns=now_ns,
                    frame_serial=frame_serial,
                    fps=fps,
                    ai_ok=ai_ok,
                    success=success,
                    reconnecting=reconnecting,
                    fresh=any_fresh,
                    error_code=error_code,
                    detections=dets,
                    extra=extra or None,
                )
                last_hb_ns = now_ns

            if frame_shm is not None and cam is not None:
                now_mono = time.monotonic()
                if frame_serial != last_frame_serial and (
                    frame_interval_s <= 0.0 or (now_mono - last_frame_at) >= frame_interval_s
                ):
                    src = frame_for_display(cam)
                    if src is not None and frame_shm.write_frame(src, frame_serial):
                        last_frame_serial = frame_serial
                        last_frame_at = now_mono
            elif frame_shm is None:
                composed = vm.get_composed()
                if composed is not None:
                    sinks.push(composed)
                sinks.flush()

            time.sleep(0 if any_fresh else 0.001)
    except Exception:
        _emit("ERROR", traceback.format_exc())
    finally:
        set_log_forwarder(None)
        if vm is not None:
            try:
                vm.release()
            except Exception:
                pass
        if machine is not None:
            try:
                machine.close()
            except Exception:
                pass
        if result_shm is not None:
            result_shm.close(unlink=False)
        if frame_shm is not None:
            frame_shm.close(unlink=False)
        try:
            evt_send.close()
        except OSError:
            pass
        try:
            cmd_recv.close()
        except OSError:
            pass


class ProcessVisionProxy:
    """Control-side VisionPort facade talking to the spawned Vision child over SHM + Pipes."""

    def __init__(
        self,
        *,
        config_path: str = "project_config.yaml",
        cfg: Optional[dict] = None,
        process_cfg: Optional[ProcessConfig] = None,
        enable_frame_shm: bool = False,
        wdt_feed: Optional[Callable[[], None]] = None,
        vision_config_path: Optional[str] = None,
        frame_shm_bytes: int = 1280 * 720 * 3,
    ) -> None:
        self._config_path = config_path
        self._cfg = cfg or {}
        self._process_cfg = process_cfg or parse_process_config(self._cfg)
        self._wdt_feed = wdt_feed or (lambda: None)
        if vision_config_path is None:
            import modules.zw_opencv_module as _viz_pkg
            vision_config_path = os.path.join(
                os.path.dirname(_viz_pkg.__file__), "config", "vision_config.yaml"
            )
        self._vision_config_path = vision_config_path

        cameras = self._cfg.get("cameras") or []
        self._pipeline_id = str(cameras[0].get("camera_id", "main")) if cameras else "main"
        self._enable_frame_shm = bool(enable_frame_shm)
        self._frame_shm_bytes = int(frame_shm_bytes)

        self._ctx = multiprocessing.get_context("spawn")
        self._result_shm: Optional[ShmResultSlot] = None
        self._frame_shm: Optional[ShmFrameSlot] = None
        self._cmd_recv = None
        self._cmd_send = None
        self._evt_recv = None
        self._evt_send = None
        self._proc = None
        self._cmd_lock = threading.Lock()
        self._started = False
        self._stopped = False

        self._seen_seq = 0
        self._seen_frame_seq = 0
        self._results_gen = 0
        self._last_snap: Optional[ShmResultSnapshot] = None
        self._cached_results_seq = -1
        self._cached_results: Dict[str, Dict[str, Any]] = {}
        self._pipe_view = _RemotePipelineView(self._pipeline_id)

        self.loaded = False
        self.labels: list[str] = []
        self.engine_id = "ai"
        self.active_model = ""

    def start(self) -> None:
        if self._started:
            return
        self._stopped = False
        self._result_shm = ShmResultSlot(create=True)
        if self._enable_frame_shm:
            self._frame_shm = ShmFrameSlot(max_bytes=self._frame_shm_bytes, create=True)
        self._cmd_recv, self._cmd_send = self._ctx.Pipe(duplex=False)
        self._evt_recv, self._evt_send = self._ctx.Pipe(duplex=False)

        disp = self._cfg.get("display") or {}
        cadence_ms = (
            disp.get("interval_ms")
            if isinstance(disp, dict) and disp.get("interval_ms") is not None
            else self._cfg.get("display_show_interval_ms")
        )
        layout_name = (
            str(disp.get("layout", "device")) if isinstance(disp, dict) else "device"
        )
        params = {
            "config_path": self._config_path,
            "vision_config_path": self._vision_config_path,
            "result_shm_name": self._result_shm.name,
            "frame_shm_name": self._frame_shm.name if self._frame_shm is not None else None,
            "cmd_recv": self._cmd_recv,
            "evt_send": self._evt_send,
            "ppid": os.getpid(),
            "vision_affinity": self._process_cfg.vision_affinity,
            "display_enabled": bool(self._cfg.get("display_enabled", True)),
            "cadence_ms": cadence_ms,
            "layout_name": layout_name,
            "pipeline_id": self._pipeline_id,
        }
        self._proc = self._ctx.Process(
            target=_vision_worker_main,
            args=(params,),
            name="vision-worker",
            daemon=True,
        )
        self._proc.start()
        # Close child-owned pipe ends in parent so EOF detects genuine process exit.
        self._cmd_recv.close()
        self._cmd_recv = None
        self._evt_send.close()
        self._evt_send = None

        deadline = time.monotonic() + self._process_cfg.startup_timeout_s
        ready = False
        while time.monotonic() < deadline:
            self._wdt_feed()
            if self._evt_recv.poll(0.2):
                while self._evt_recv.poll(0):
                    try:
                        kind, payload = self._evt_recv.recv()
                    except (EOFError, OSError):
                        break
                    if kind == "LOG":
                        log_print(f"[VIZ] {payload}")
                    elif kind == "ERROR":
                        self.stop()
                        raise RuntimeError(f"Vision worker failed during startup:\n{payload}")
                    elif kind == "READY":
                        if isinstance(payload, dict):
                            self.loaded = bool(payload.get("ai_ok", False))
                            self.labels = list(payload.get("labels", ()))
                            self.engine_id = str(payload.get("engine_id", "ai"))
                            self.active_model = str(payload.get("active_model", ""))
                            self._pipeline_id = str(payload.get("pipeline_id", self._pipeline_id))
                            self._pipe_view.pipeline_id = self._pipeline_id
                        ready = True
                        break
                if ready:
                    break
            if not self._proc.is_alive():
                exitcode = self._proc.exitcode
                self.stop()
                raise RuntimeError(f"Vision worker exited during startup (exitcode={exitcode})")

        if not ready:
            self.stop()
            raise TimeoutError(
                f"Vision worker did not become ready within {self._process_cfg.startup_timeout_s}s"
            )
        self._started = True

    def is_alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def is_healthy(self, now_ns: Optional[int] = None) -> bool:
        if not self.is_alive() or self._result_shm is None:
            return False
        hb_ns = self._result_shm.read_heartbeat_ns()
        if hb_ns <= 0:
            return False
        now = time.monotonic_ns() if now_ns is None else int(now_ns)
        timeout_ns = int(self._process_cfg.heartbeat_timeout_s * 1_000_000_000)
        return (now - hb_ns) < timeout_ns

    def poll_events(self) -> None:
        if self._evt_recv is None:
            return
        try:
            while self._evt_recv.poll(0):
                kind, payload = self._evt_recv.recv()
                if kind == "LOG":
                    log_print(f"[VIZ] {payload}")
                elif kind == "ERROR":
                    logger.error("Vision worker error:\n%s", payload)
        except (EOFError, OSError):
            pass

    def _refresh(self) -> None:
        if self._result_shm is not None:
            snap = self._result_shm.read(self._seen_seq)
            if snap is not None:
                self._seen_seq = snap.seq
                if snap.fresh or self._results_gen == 0:
                    self._results_gen += 1
                self._last_snap = snap
                self.loaded = snap.ai_ok
                self._pipe_view.camera.frame_serial = snap.frame_serial
                if self._cached_results_seq != snap.seq:
                    res = self._build_results_map(snap)
                    self._cached_results = res
                    self._cached_results_seq = snap.seq
                    self._pipe_view.last_results = res.get(self._pipeline_id, {})
        if self._frame_shm is not None:
            f_out = self._frame_shm.read_frame(self._seen_frame_seq)
            if f_out is not None:
                fseq, fserial, frame = f_out
                self._seen_frame_seq = fseq
                self._pipe_view.camera.frame_serial = fserial
                self._pipe_view.camera.last_frame = frame

    def _build_results_map(self, snap: ShmResultSnapshot) -> Dict[str, Dict[str, Any]]:
        dets = list(snap.detections)
        if self.labels:
            for d in dets:
                if not d.label and 0 <= d.class_id < len(self.labels):
                    d.label = self.labels[d.class_id]
        ai_res = _RemoteResult(
            task_name="ai_inference",
            result_data={"detections": dets} if snap.success else {},
            success=snap.success,
            error_code=snap.error_code,
        )
        pipe_map: Dict[str, Any] = {"ai_inference": ai_res}
        for k, v in snap.extra.items():
            pipe_map[k] = _RemoteResult(task_name=k, result_data=v, success=True)
        return {self._pipeline_id: pipe_map}

    @property
    def results_gen(self) -> int:
        self._refresh()
        return self._results_gen

    def get_all_results(self) -> Dict[str, Dict[str, Any]]:
        self._refresh()
        if not self._cached_results:
            return {self._pipeline_id: {}}
        return self._cached_results

    def get_results(self, pipeline_id: str = "main") -> Dict[str, Any]:
        return self.get_all_results().get(pipeline_id, {})

    def get_pipeline(self, pipeline_id: str) -> Optional[_RemotePipelineView]:
        self._refresh()
        if pipeline_id == self._pipeline_id:
            return self._pipe_view
        return None

    def get_pipeline_fps(self, pipeline_id: str) -> float:
        self._refresh()
        if self._last_snap is not None and pipeline_id == self._pipeline_id:
            return self._last_snap.fps
        return 0.0

    def get_composed(self) -> Any:
        return None

    def _send_cmd(self, kind: str, payload: Any = None) -> bool:
        if self._cmd_send is None or self._stopped:
            return False
        with self._cmd_lock:
            try:
                self._cmd_send.send((kind, payload))
                return True
            except (BrokenPipeError, OSError):
                return False

    def enable_task(self, pipeline_id: str, task_name: str) -> bool:
        return self._send_cmd("ENABLE_TASK", (pipeline_id, task_name))

    def disable_task(self, pipeline_id: str, task_name: str) -> bool:
        return self._send_cmd("DISABLE_TASK", (pipeline_id, task_name))

    def set_task_enabled(self, pipeline_id: str, task_name: str, enabled: bool) -> bool:
        return self.enable_task(pipeline_id, task_name) if enabled else self.disable_task(pipeline_id, task_name)

    def set_render_enabled(self, enabled: Optional[bool]) -> None:
        if enabled is not None:
            self._send_cmd("SET_RENDER", bool(enabled))

    def set_display_cadence_ms(self, interval_ms: Optional[float]) -> None:
        self._send_cmd("SET_CADENCE", interval_ms)

    def set_processor_target(self, pipeline_id: str, task_name: str, color: Any) -> None:
        self._send_cmd("SET_PROCESSOR_TARGET", (pipeline_id, task_name, color))

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._started = False
        if self._cmd_send is not None:
            with self._cmd_lock:
                try:
                    self._cmd_send.send(("SHUTDOWN", None))
                except (BrokenPipeError, OSError):
                    pass
                try:
                    self._cmd_send.close()
                except OSError:
                    pass
            self._cmd_send = None
        if self._proc is not None:
            if self._proc.is_alive():
                self._proc.join(timeout=3.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
            if self._proc.is_alive():
                self._proc.kill()
                self._proc.join(timeout=1.0)
            self._proc = None
        if self._evt_recv is not None:
            try:
                self._evt_recv.close()
            except OSError:
                pass
            self._evt_recv = None
        if self._result_shm is not None:
            self._result_shm.close(unlink=True)
            self._result_shm = None
        if self._frame_shm is not None:
            self._frame_shm.close(unlink=True)
            self._frame_shm = None

    def release(self) -> None:
        self.stop()
