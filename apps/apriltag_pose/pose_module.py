from __future__ import annotations

import time
from typing import Any, Mapping, Optional

import cv2

from apps.apriltag_pose.logic import CameraIntrinsics, PoseSmoother, TagPose, solve_apriltag_pose
from framework.runtime.channels import FrameReader, SlotReader, SlotWriter
from framework.runtime.descriptor import DomainContext
from utils.log_util import log_print


class AprilTagPoseModule:
    def __init__(self) -> None:
        self._obs_reader: Optional[SlotReader[Any]] = None
        self._pose_writer: Optional[SlotWriter[Any]] = None
        self._frame_reader: Optional[FrameReader] = None
        self._at_cfg: dict[str, Any] = {}
        self._tag_size_mm: float = 80.0
        self._target_id: Optional[int] = None
        self._smoother: PoseSmoother = PoseSmoother(alpha=0.35)
        self._seen_obs_seq: int = 0
        self._seen_frame_seq: int = 0
        self._log_interval_s: float = 0.25
        self._last_log_at: float = 0.0
        self._had_target: bool = False
        self._show_window: bool = False
        self._window_title: str = "Zulu-Walker AprilTag Pose"
        self.exit_requested: bool = False
        self.last_pose: Optional[TagPose] = None

    def setup(self, ctx: DomainContext) -> None:
        cfg = ctx.config or {}
        self._at_cfg = dict(cfg.get("apriltag") or {})
        self._tag_size_mm = float(self._at_cfg.get("tag_size_mm", 80.0))
        raw_target = self._at_cfg.get("target_id")
        self._target_id = None if raw_target is None else int(raw_target)
        self._smoother = PoseSmoother(alpha=float(self._at_cfg.get("ema_alpha", 0.35)))
        self._log_interval_s = max(0.0, float(self._at_cfg.get("log_interval_s", 0.25)))
        self._show_window = bool(self._at_cfg.get("show_window", False))
        self._window_title = str(self._at_cfg.get("window_title", "Zulu-Walker AprilTag Pose"))

        self._obs_reader = (
            ctx.channels.slot_reader("tag_obs") if "tag_obs" in ctx.channels else None
        )
        self._pose_writer = (
            ctx.channels.slot_writer("tag_pose") if "tag_pose" in ctx.channels else None
        )
        self._frame_reader = (
            ctx.channels.frame_reader("preview_frm") if "preview_frm" in ctx.channels else None
        )

    def start(self) -> None:
        pass

    def _select_primary(self, poses: list[TagPose]) -> Optional[TagPose]:
        if not poses:
            return None
        if self._target_id is not None:
            for p in poses:
                if p.tag_id == self._target_id:
                    return p
            return None
        return min(poses, key=lambda p: p.distance_mm)

    def step(self) -> bool:
        did_work = False
        if self._obs_reader is not None:
            snap = self._obs_reader.read(self._seen_obs_seq)
            if snap is not None:
                self._seen_obs_seq = snap.seq
                val = snap.value
                if isinstance(val, Mapping):
                    w = int(val.get("frame_width", 0))
                    h = int(val.get("frame_height", 0))
                    serial = int(val.get("frame_serial", 0))
                    fps = float(val.get("vision_fps", 0.0))
                    det_ms = float(val.get("det_ms", 0.0))
                    raw_tags = val.get("tags") or ()
                    now = time.monotonic()
                    if w > 0 and h > 0 and raw_tags:
                        intr = CameraIntrinsics.from_config(self._at_cfg, w, h)
                        solved: list[TagPose] = []
                        for item in raw_tags:
                            raw_pose = solve_apriltag_pose(
                                item["corners"],
                                self._tag_size_mm,
                                intr,
                                tag_id=int(item["tag_id"]),
                                frame_serial=serial,
                            )
                            solved.append(self._smoother.update(raw_pose))
                        primary = self._select_primary(solved)
                        if primary is not None:
                            self.last_pose = primary
                            self._had_target = True
                            if self._pose_writer is not None:
                                self._pose_writer.publish(primary.to_dict(), hb_ns=time.monotonic_ns())
                            if self._log_interval_s <= 0.0 or (now - self._last_log_at) >= self._log_interval_s:
                                self._last_log_at = now
                                log_print(
                                    f"[AprilTag] #{serial} fps={fps:.1f} det={det_ms:.1f}ms tags={len(solved)} id={primary.tag_id} "
                                    f"dist={primary.distance_mm / 10.0:.1f}cm "
                                    f"az={primary.azimuth_deg:+.1f}deg el={primary.elevation_deg:+.1f}deg "
                                    f"xyz=({primary.x_mm:+.0f},{primary.y_mm:+.0f},{primary.z_mm:.0f})mm "
                                    f"ypr=({primary.yaw_deg:+.1f},{primary.pitch_deg:+.1f},{primary.roll_deg:+.1f})"
                                )
                            did_work = True
                    elif self._had_target or (now - self._last_log_at) >= max(1.0, self._log_interval_s * 4.0):
                        self._had_target = False
                        self._last_log_at = now
                        log_print(f"[AprilTag] #{serial} fps={fps:.1f} det={det_ms:.1f}ms no tag detected")

        if self._show_window and self._frame_reader is not None:
            f_out = self._frame_reader.read_frame(self._seen_frame_seq)
            if f_out is not None:
                fseq, _serial, frame = f_out
                self._seen_frame_seq = fseq
                cv2.imshow(self._window_title, frame)
                did_work = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                self.exit_requested = True

        return did_work

    def stop(self) -> None:
        if self._show_window:
            try:
                cv2.destroyWindow(self._window_title)
            except cv2.error:
                pass
        self._obs_reader = None
        self._pose_writer = None
        self._frame_reader = None
