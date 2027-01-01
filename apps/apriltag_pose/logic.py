from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

import cv2
import numpy as np

_APRILTAG_DICTS = {
    "tag36h11": cv2.aruco.DICT_APRILTAG_36h11,
    "tag25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "tag16h5": cv2.aruco.DICT_APRILTAG_16h5,
}

_SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.05)


@dataclass(frozen=True, slots=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if self.fx <= 0.0 or self.fy <= 0.0:
            raise ValueError(f"Focal lengths must be > 0, got fx={self.fx}, fy={self.fy}")

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 65.0) -> CameraIntrinsics:
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions: {width}x{height}")
        if not (1.0 < hfov_deg < 179.0):
            raise ValueError(f"hfov_deg must be in (1, 179), got {hfov_deg}")
        f = (width * 0.5) / math.tan(math.radians(hfov_deg * 0.5))
        return cls(fx=f, fy=f, cx=width * 0.5, cy=height * 0.5)

    @classmethod
    def from_config(
        cls,
        cfg: Mapping[str, Any],
        width: int,
        height: int,
    ) -> CameraIntrinsics:
        intr = cfg.get("intrinsics")
        if isinstance(intr, Mapping) and intr.get("fx") is not None and intr.get("fy") is not None:
            dist = tuple(float(v) for v in (intr.get("dist") or (0.0, 0.0, 0.0, 0.0, 0.0)))
            return cls(
                fx=float(intr["fx"]),
                fy=float(intr["fy"]),
                cx=float(intr.get("cx", width * 0.5)),
                cy=float(intr.get("cy", height * 0.5)),
                dist_coeffs=dist,
            )
        hfov = float(cfg.get("hfov_deg", 65.0))
        return cls.from_fov(width, height, hfov_deg=hfov)

    def matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def dist(self) -> np.ndarray:
        return np.array(self.dist_coeffs, dtype=np.float64).reshape(-1, 1)


@dataclass(frozen=True, slots=True)
class TagPose:
    tag_id: int
    frame_serial: int
    x_mm: float
    y_mm: float
    z_mm: float
    distance_mm: float
    azimuth_deg: float
    elevation_deg: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    rvec: tuple[float, float, float]
    tvec: tuple[float, float, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tag_id": self.tag_id,
            "frame_serial": self.frame_serial,
            "x_mm": round(self.x_mm, 2),
            "y_mm": round(self.y_mm, 2),
            "z_mm": round(self.z_mm, 2),
            "distance_mm": round(self.distance_mm, 2),
            "azimuth_deg": round(self.azimuth_deg, 2),
            "elevation_deg": round(self.elevation_deg, 2),
            "yaw_deg": round(self.yaw_deg, 2),
            "pitch_deg": round(self.pitch_deg, 2),
            "roll_deg": round(self.roll_deg, 2),
            "rvec": [float(v) for v in self.rvec],
            "tvec": [float(v) for v in self.tvec],
        }


def make_aruco_detector(
    family: str = "tag36h11",
    *,
    fast_mode: bool = True,
) -> cv2.aruco.ArucoDetector:
    if family not in _APRILTAG_DICTS:
        raise ValueError(f"Unsupported AprilTag family {family!r}; expected {sorted(_APRILTAG_DICTS)}")
    dictionary = cv2.aruco.getPredefinedDictionary(_APRILTAG_DICTS[family])
    params = cv2.aruco.DetectorParameters()
    if fast_mode:
        params.adaptiveThreshWinSizeMin = 11
        params.adaptiveThreshWinSizeMax = 11
        params.adaptiveThreshWinSizeStep = 10
        params.minMarkerPerimeterRate = 0.05
    else:
        params.adaptiveThreshWinSizeMin = 7
        params.adaptiveThreshWinSizeMax = 21
        params.adaptiveThreshWinSizeStep = 14
        params.minMarkerPerimeterRate = 0.04
    params.polygonalApproxAccuracyRate = 0.05
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    return cv2.aruco.ArucoDetector(dictionary, params)


def _to_gray(img: np.ndarray, is_rgb: bool) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        code = cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(img, code)
    raise ValueError(f"Expected 2D or 3D image, got shape {img.shape}")


def _refine_corners_local(
    frame: np.ndarray,
    pts: np.ndarray,
    is_rgb: bool,
    pad: int = 12,
) -> np.ndarray:
    h, w = int(frame.shape[0]), int(frame.shape[1])
    x0 = max(0, int(math.floor(float(np.min(pts[:, 0])))) - pad)
    y0 = max(0, int(math.floor(float(np.min(pts[:, 1])))) - pad)
    x1 = min(w, int(math.ceil(float(np.max(pts[:, 0])))) + pad)
    y1 = min(h, int(math.ceil(float(np.max(pts[:, 1])))) + pad)
    if (x1 - x0) < 12 or (y1 - y0) < 12:
        return pts
    crop_gray = _to_gray(frame[y0:y1, x0:x1], is_rgb)
    local_pts = np.ascontiguousarray(pts - np.array([x0, y0], dtype=np.float32), dtype=np.float32).reshape(-1, 1, 2)
    cv2.cornerSubPix(crop_gray, local_pts, (5, 5), (-1, -1), _SUBPIX_CRITERIA)
    return local_pts.reshape(4, 2) + np.array([x0, y0], dtype=np.float32)


def _detect_in_patch(
    patch: np.ndarray,
    detector: cv2.aruco.ArucoDetector,
    *,
    scale: float,
    is_rgb: bool,
    offset_x: int,
    offset_y: int,
    full_frame: np.ndarray,
    refine_subpix: bool,
) -> list[dict[str, Any]]:
    ph, pw = int(patch.shape[0]), int(patch.shape[1])
    if scale < 1.0:
        dw = max(32, int(round(pw * scale)))
        dh = max(32, int(round(ph * scale)))
        small = cv2.resize(patch, (dw, dh), interpolation=cv2.INTER_NEAREST)
        det_gray = _to_gray(small, is_rgb)
        sx = pw / float(dw)
        sy = ph / float(dh)
    else:
        det_gray = _to_gray(patch, is_rgb)
        sx = 1.0
        sy = 1.0

    corners_list, ids, _ = detector.detectMarkers(det_gray)
    if ids is None or len(ids) == 0:
        return []

    fh, fw = int(full_frame.shape[0]), int(full_frame.shape[1])
    out: list[dict[str, Any]] = []
    for marker_corners, marker_id in zip(corners_list, ids.flatten()):
        pts = marker_corners.reshape(4, 2).astype(np.float32)
        if scale < 1.0:
            pts[:, 0] *= sx
            pts[:, 1] *= sy
        if offset_x or offset_y:
            pts[:, 0] += float(offset_x)
            pts[:, 1] += float(offset_y)
        pts[:, 0] = np.clip(pts[:, 0], 0.0, float(fw - 1))
        pts[:, 1] = np.clip(pts[:, 1], 0.0, float(fh - 1))
        if refine_subpix:
            pts = _refine_corners_local(full_frame, pts, is_rgb)
        out.append({
            "tag_id": int(marker_id),
            "corners": [[float(x), float(y)] for x, y in pts],
        })
    return out


def compute_tracking_roi(
    tags: Sequence[Mapping[str, Any]],
    frame_w: int,
    frame_h: int,
    *,
    margin_scale: float = 2.0,
    min_side: int = 120,
) -> Optional[tuple[int, int, int, int]]:
    if not tags or frame_w <= 0 or frame_h <= 0:
        return None
    xs: list[float] = []
    ys: list[float] = []
    for item in tags:
        for x, y in item["corners"]:
            xs.append(float(x))
            ys.append(float(y))
    bx0, bx1 = min(xs), max(xs)
    by0, by1 = min(ys), max(ys)
    cx = (bx0 + bx1) * 0.5
    cy = (by0 + by1) * 0.5
    half_w = max(min_side * 0.5, (bx1 - bx0) * 0.5 * margin_scale)
    half_h = max(min_side * 0.5, (by1 - by0) * 0.5 * margin_scale)
    x0 = max(0, int(math.floor(cx - half_w)))
    y0 = max(0, int(math.floor(cy - half_h)))
    x1 = min(frame_w, int(math.ceil(cx + half_w)))
    y1 = min(frame_h, int(math.ceil(cy + half_h)))
    if (x1 - x0) * (y1 - y0) >= int(frame_w * frame_h * 0.65):
        return None
    return (x0, y0, x1, y1)


def detect_apriltags(
    frame: np.ndarray,
    detector: cv2.aruco.ArucoDetector,
    *,
    detect_scale: float = 1.0,
    is_rgb: bool = False,
    refine_subpix: bool = True,
    roi: Optional[tuple[int, int, int, int]] = None,
) -> list[dict[str, Any]]:
    if not (0.0 < detect_scale <= 1.0):
        raise ValueError(f"detect_scale must be in (0, 1], got {detect_scale}")
    if frame.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {frame.shape}")

    if roi is not None:
        rx0, ry0, rx1, ry1 = roi
        if (rx1 - rx0) >= 32 and (ry1 - ry0) >= 32:
            crop = frame[ry0:ry1, rx0:rx1]
            max_side = max(rx1 - rx0, ry1 - ry0)
            roi_scale = min(1.0, 160.0 / float(max_side))
            found = _detect_in_patch(
                crop,
                detector,
                scale=roi_scale,
                is_rgb=is_rgb,
                offset_x=rx0,
                offset_y=ry0,
                full_frame=frame,
                refine_subpix=refine_subpix,
            )
            if found:
                return found

    return _detect_in_patch(
        frame,
        detector,
        scale=detect_scale,
        is_rgb=is_rgb,
        offset_x=0,
        offset_y=0,
        full_frame=frame,
        refine_subpix=refine_subpix,
    )


def _rotation_matrix_to_ypr_deg(rot: np.ndarray) -> tuple[float, float, float]:
    aligned = rot @ np.diag([1.0, -1.0, -1.0])
    sy = math.hypot(float(aligned[0, 0]), float(aligned[1, 0]))
    if sy > 1e-6:
        yaw = math.atan2(-float(aligned[2, 0]), sy)
        pitch = math.atan2(float(aligned[2, 1]), float(aligned[2, 2]))
        roll = math.atan2(float(aligned[1, 0]), float(aligned[0, 0]))
    else:
        yaw = math.atan2(-float(aligned[2, 0]), sy)
        pitch = math.atan2(-float(aligned[1, 2]), float(aligned[1, 1]))
        roll = 0.0
    return (
        math.degrees(yaw),
        math.degrees(pitch),
        math.degrees(roll),
    )


def solve_apriltag_pose(
    corners: Sequence[Sequence[float]],
    tag_size_mm: float,
    intrinsics: CameraIntrinsics,
    *,
    tag_id: int = 0,
    frame_serial: int = 0,
) -> TagPose:
    if tag_size_mm <= 0.0:
        raise ValueError(f"tag_size_mm must be > 0, got {tag_size_mm}")
    img_pts = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    half = tag_size_mm * 0.5
    obj_pts = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float64,
    )
    ok, rvec, tvec = cv2.solvePnP(
        obj_pts,
        img_pts,
        intrinsics.matrix(),
        intrinsics.dist(),
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    if not ok:
        raise ValueError(f"solvePnP failed for tag_id={tag_id}")

    t = tvec.reshape(3)
    r = rvec.reshape(3)
    x_mm, y_mm, z_mm = float(t[0]), float(t[1]), float(t[2])
    dist_mm = math.sqrt(x_mm * x_mm + y_mm * y_mm + z_mm * z_mm)
    azimuth_deg = math.degrees(math.atan2(x_mm, z_mm))
    elevation_deg = math.degrees(math.atan2(-y_mm, math.hypot(x_mm, z_mm)))
    rot, _ = cv2.Rodrigues(r)
    yaw_deg, pitch_deg, roll_deg = _rotation_matrix_to_ypr_deg(rot)

    return TagPose(
        tag_id=int(tag_id),
        frame_serial=int(frame_serial),
        x_mm=x_mm,
        y_mm=y_mm,
        z_mm=z_mm,
        distance_mm=dist_mm,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        roll_deg=roll_deg,
        rvec=(float(r[0]), float(r[1]), float(r[2])),
        tvec=(x_mm, y_mm, z_mm),
    )


def _blend_angle_deg(prev: float, cur: float, alpha: float) -> float:
    delta = (cur - prev + 180.0) % 360.0 - 180.0
    out = prev + alpha * delta
    return ((out + 180.0) % 360.0) - 180.0


class PoseSmoother:
    def __init__(self, alpha: float = 0.35) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1], got {alpha}")
        self._alpha = float(alpha)
        self._state: dict[int, TagPose] = {}

    def update(self, pose: TagPose) -> TagPose:
        prev = self._state.get(pose.tag_id)
        if prev is None or self._alpha >= 1.0:
            self._state[pose.tag_id] = pose
            return pose
        a = self._alpha
        b = 1.0 - a
        x = b * prev.x_mm + a * pose.x_mm
        y = b * prev.y_mm + a * pose.y_mm
        z = b * prev.z_mm + a * pose.z_mm
        smoothed = TagPose(
            tag_id=pose.tag_id,
            frame_serial=pose.frame_serial,
            x_mm=x,
            y_mm=y,
            z_mm=z,
            distance_mm=math.sqrt(x * x + y * y + z * z),
            azimuth_deg=_blend_angle_deg(prev.azimuth_deg, pose.azimuth_deg, a),
            elevation_deg=_blend_angle_deg(prev.elevation_deg, pose.elevation_deg, a),
            yaw_deg=_blend_angle_deg(prev.yaw_deg, pose.yaw_deg, a),
            pitch_deg=_blend_angle_deg(prev.pitch_deg, pose.pitch_deg, a),
            roll_deg=_blend_angle_deg(prev.roll_deg, pose.roll_deg, a),
            rvec=pose.rvec,
            tvec=(x, y, z),
        )
        self._state[pose.tag_id] = smoothed
        return smoothed


def draw_pose_overlay(
    frame_bgr: np.ndarray,
    corners: Sequence[Sequence[float]],
    pose: TagPose,
    intrinsics: CameraIntrinsics,
    tag_size_mm: float,
) -> np.ndarray:
    pts = np.asarray(corners, dtype=np.int32).reshape(4, 2)
    cv2.polylines(frame_bgr, [pts], isClosed=True, color=(0, 255, 0), thickness=2)
    cv2.circle(frame_bgr, tuple(pts[0]), 4, (0, 255, 255), -1)

    axis_len = tag_size_mm * 0.6
    axis_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [axis_len, 0.0, 0.0],
            [0.0, axis_len, 0.0],
            [0.0, 0.0, axis_len],
        ],
        dtype=np.float64,
    )
    proj, _ = cv2.projectPoints(
        axis_pts,
        np.array(pose.rvec, dtype=np.float64).reshape(3, 1),
        np.array(pose.tvec, dtype=np.float64).reshape(3, 1),
        intrinsics.matrix(),
        intrinsics.dist(),
    )
    p = proj.reshape(4, 2).astype(np.int32)
    origin = tuple(p[0])
    cv2.line(frame_bgr, origin, tuple(p[1]), (0, 0, 255), 2)
    cv2.line(frame_bgr, origin, tuple(p[2]), (0, 255, 0), 2)
    cv2.line(frame_bgr, origin, tuple(p[3]), (255, 0, 0), 2)

    cx = int(np.mean(pts[:, 0]))
    cy = max(18, int(np.min(pts[:, 1])) - 8)
    cv2.putText(
        frame_bgr,
        f"ID:{pose.tag_id} {pose.distance_mm / 10.0:.1f}cm",
        (max(4, cx - 45), cy),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        2,
    )
    return frame_bgr


def draw_debug_hud(
    frame_bgr: np.ndarray,
    poses: Sequence[TagPose],
    *,
    fps: float,
    frame_serial: int,
    family: str,
    tag_size_mm: float,
) -> np.ndarray:
    h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    bar_h = 74 if poses else 34
    cv2.rectangle(frame_bgr, (0, 0), (w, min(h, bar_h)), (18, 18, 18), -1)

    status = f"Tags:{len(poses)}" if poses else "NO TAG"
    status_color = (0, 255, 0) if poses else (0, 180, 255)
    header = f"AprilTag[{family} {tag_size_mm:.0f}mm] FPS:{fps:4.1f} #{frame_serial} {status}"
    cv2.putText(frame_bgr, header, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

    if poses:
        primary = min(poses, key=lambda p: p.distance_mm)
        line2 = (
            f"ID:{primary.tag_id} Dist:{primary.distance_mm / 10.0:.1f}cm "
            f"Az:{primary.azimuth_deg:+.1f}deg El:{primary.elevation_deg:+.1f}deg"
        )
        line3 = (
            f"XYZ:({primary.x_mm:+.0f},{primary.y_mm:+.0f},{primary.z_mm:.0f})mm "
            f"YPR:({primary.yaw_deg:+.1f},{primary.pitch_deg:+.1f},{primary.roll_deg:+.1f})"
        )
        cv2.putText(frame_bgr, line2, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(frame_bgr, line3, (8, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 0), 1)

    return frame_bgr
