from __future__ import annotations

import time
from typing import Any, Optional

import cv2
import numpy as np

from apps.apriltag_pose.logic import (
    CameraIntrinsics,
    TagPose,
    compute_tracking_roi,
    detect_apriltags,
    draw_debug_hud,
    draw_pose_overlay,
    make_aruco_detector,
    solve_apriltag_pose,
)
from framework.hal.interface.sink import SinkGroup
from framework.hal.sink import MaixLcdSink
from framework.runtime.channels import FrameWriter, SlotWriter
from framework.runtime.descriptor import DomainContext


class AprilTagVisionModule:
    def __init__(self) -> None:
        self._camera: Any = None
        self._detector: Any = None
        self._obs_writer: Optional[SlotWriter[Any]] = None
        self._frame_writer: Optional[FrameWriter] = None
        self._sinks: Optional[SinkGroup] = None
        self._family: str = "tag36h11"
        self._tag_size_mm: float = 80.0
        self._detect_scale: float = 0.33
        self._refine_subpix: bool = True
        self._roi_tracking: bool = True
        self._tracking_roi: Optional[tuple[int, int, int, int]] = None
        self._at_cfg: dict[str, Any] = {}
        self._render_overlay: bool = True
        self._render_interval_s: float = 0.0
        self._last_render_at: float = 0.0
        self._last_serial: int = 0
        self._fps: float = 0.0
        self._fps_win_t0: float = 0.0
        self._fps_win_count: int = 0
        self._det_ms_ema: float = 0.0

    def setup(self, ctx: DomainContext) -> None:
        cfg = ctx.config or {}
        self._at_cfg = dict(cfg.get("apriltag") or {})
        cv_threads = self._at_cfg.get("cv_threads")
        if cv_threads is not None:
            cv2.setNumThreads(max(1, int(cv_threads)))

        self._family = str(self._at_cfg.get("family", "tag36h11"))
        self._tag_size_mm = float(self._at_cfg.get("tag_size_mm", 80.0))
        self._detect_scale = float(self._at_cfg.get("detect_scale", 0.33))
        self._refine_subpix = bool(self._at_cfg.get("refine_subpix", True))
        self._roi_tracking = bool(self._at_cfg.get("roi_tracking", True))
        self._render_overlay = bool(self._at_cfg.get("render_overlay", True))
        fast_mode = bool(self._at_cfg.get("fast_mode", True))
        raw_max_id = self._at_cfg.get("max_tag_id", 32)
        max_tag_id = None if raw_max_id is None else int(raw_max_id)
        self._detector = make_aruco_detector(
            self._family,
            fast_mode=fast_mode,
            max_tag_id=max_tag_id,
        )

        cameras = cfg.get("cameras") or []
        cam_id = str(self._at_cfg.get("camera_id") or (cameras[0]["camera_id"] if cameras else "main"))
        self._camera = ctx.machine.camera_hub.get(cam_id)
        if self._camera is None:
            raise RuntimeError(f"AprilTagVisionModule: camera '{cam_id}' not found in camera_hub")

        self._obs_writer = (
            ctx.channels.slot_writer("tag_obs") if "tag_obs" in ctx.channels else None
        )
        self._frame_writer = (
            ctx.channels.frame_writer("preview_frm") if "preview_frm" in ctx.channels else None
        )
        self._sinks = SinkGroup()
        interval_ms = cfg.get("display_show_interval_ms")
        self._render_interval_s = max(0.0, float(interval_ms) / 1000.0) if interval_ms else 0.0
        local_display = getattr(ctx.machine, "display", None)
        if self._frame_writer is None and local_display is not None and bool(cfg.get("display_enabled", True)):
            self._sinks.add(MaixLcdSink(local_display, interval_ms=interval_ms))
        self._tracking_roi = None
        self._det_ms_ema = 0.0
        self._fps_win_t0 = time.monotonic()
        self._fps_win_count = 0

    def start(self) -> None:
        pass

    def _update_fps(self) -> float:
        self._fps_win_count += 1
        now = time.monotonic()
        dt = now - self._fps_win_t0
        if dt >= 0.5:
            self._fps = self._fps_win_count / dt
            self._fps_win_t0 = now
            self._fps_win_count = 0
        return self._fps

    def step(self) -> bool:
        if self._camera is None:
            return False
        frame = self._camera.read_raw()
        if frame is None:
            return False
        serial = int(getattr(self._camera, "frame_serial", 0) or (self._last_serial + 1))
        self._last_serial = serial
        fps = self._update_fps()
        h, w = int(frame.shape[0]), int(frame.shape[1])

        rgb = getattr(self._camera, "_last_rgb", None)
        has_rgb = isinstance(rgb, np.ndarray) and rgb.shape[:2] == (h, w)
        src = rgb if has_rgb else frame

        roi = self._tracking_roi if self._roi_tracking else None
        t_det0 = time.monotonic()
        tags = detect_apriltags(
            src,
            self._detector,
            detect_scale=self._detect_scale,
            is_rgb=has_rgb,
            refine_subpix=self._refine_subpix,
            roi=roi,
        )
        det_ms = (time.monotonic() - t_det0) * 1000.0
        self._det_ms_ema = det_ms if self._det_ms_ema <= 0.0 else (0.8 * self._det_ms_ema + 0.2 * det_ms)
        self._tracking_roi = compute_tracking_roi(tags, w, h) if self._roi_tracking else None

        if self._obs_writer is not None:
            self._obs_writer.publish(
                {
                    "frame_serial": serial,
                    "frame_width": w,
                    "frame_height": h,
                    "vision_fps": round(fps, 1),
                    "det_ms": round(self._det_ms_ema, 1),
                    "tags": tags,
                },
                hb_ns=time.monotonic_ns(),
            )

        has_sink = self._sinks is not None and bool(getattr(self._sinks, "_sinks", ()))
        if self._frame_writer is not None or has_sink:
            now = time.monotonic()
            if self._render_interval_s > 0.0 and (now - self._last_render_at) < self._render_interval_s:
                return True
            self._last_render_at = now

            raw_img = getattr(self._camera, "last_raw", None)
            use_zero_copy_rgb = self._frame_writer is None and has_rgb and raw_img is not None
            vis = rgb if use_zero_copy_rgb else (np.ascontiguousarray(frame) if self._render_overlay else frame)

            if self._render_overlay:
                poses: list[TagPose] = []
                if tags:
                    intr = CameraIntrinsics.from_config(self._at_cfg, w, h)
                    for item in tags:
                        pose = solve_apriltag_pose(
                            item["corners"],
                            self._tag_size_mm,
                            intr,
                            tag_id=item["tag_id"],
                            frame_serial=serial,
                        )
                        poses.append(pose)
                        draw_pose_overlay(
                            vis,
                            item["corners"],
                            pose,
                            intr,
                            self._tag_size_mm,
                            is_rgb=use_zero_copy_rgb,
                        )
                draw_debug_hud(
                    vis,
                    poses,
                    fps=fps,
                    frame_serial=serial,
                    family=self._family,
                    tag_size_mm=self._tag_size_mm,
                    det_ms=self._det_ms_ema,
                    is_rgb=use_zero_copy_rgb,
                )
            if self._frame_writer is not None:
                self._frame_writer.write_frame(vis, serial)
            elif self._sinks is not None:
                self._sinks.push(raw_img if use_zero_copy_rgb else vis)
                self._sinks.flush()

        return True

    def stop(self) -> None:
        self._camera = None
        self._detector = None
        self._obs_writer = None
        self._frame_writer = None
        self._sinks = None
        self._tracking_roi = None
