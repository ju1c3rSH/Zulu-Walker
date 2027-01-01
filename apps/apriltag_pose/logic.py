from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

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


def make_aruco_detector(family: str = "tag36h11") -> cv2.aruco.ArucoDetector:
    if family not in _APRILTAG_DICTS:
        raise ValueError(f"Unsupported AprilTag family {family!r}; expected {sorted(_APRILTAG_DICTS)}")
    dictionary = cv2.aruco.getPredefinedDictionary(_APRILTAG_DICTS[family])
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 7
    params.adaptiveThreshWinSizeMax = 21
    params.adaptiveThreshWinSizeStep = 14
    params.minMarkerPerimeterRate = 0.04
    params.polygonalApproxAccuracyRate = 0.05
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
    return cv2.aruco.ArucoDetector(dictionary, params)


def detect_apriltags(
    frame: np.ndarray,
    detector: cv2.aruco.ArucoDetector,
    *,
    detect_scale: float = 1.0,
    is_rgb: bool = False,
    refine_subpix: bool = True,
) -> list[dict[str, Any]]:
    if not (0.0 < detect_scale <= 1.0):
        raise ValueError(f"detect_scale must be in (0, 1], got {detect_scale}")
    if frame.ndim == 3:
        code = cv2.COLOR_RGB2GRAY if is_rgb else cv2.COLOR_BGR2GRAY
        gray = cv2.cvtColor(frame, code)
    elif frame.ndim == 2:
        gray = frame
    else:
        raise ValueError(f"Expected 2D or 3D image, got shape {frame.shape}")

    if detect_scale < 1.0:
        det_gray = cv2.resize(
            gray,
            None,
            fx=detect_scale,
            fy=detect_scale,
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        det_gray = gray

    corners_list, ids, _ = detector.detectMarkers(det_gray)
    if ids is None or len(ids) == 0:
        return []

    inv_scale = 1.0 / detect_scale
    h, w = int(gray.shape[0]), int(gray.shape[1])
    out: list[dict[str, Any]] = []
    for marker_corners, marker_id in zip(corners_list, ids.flatten()):
        pts = marker_corners.reshape(4, 2).astype(np.float32)
        if detect_scale < 1.0:
            pts *= inv_scale
            pts[:, 0] = np.clip(pts[:, 0], 0.0, float(w - 1))
            pts[:, 1] = np.clip(pts[:, 1], 0.0, float(h - 1))
        if refine_subpix:
            refined = pts.reshape(-1, 1, 2)
            cv2.cornerSubPix(gray, refined, (5, 5), (-1, -1), _SUBPIX_CRITERIA)
            pts = refined.reshape(4, 2)
        out.append({
            "tag_id": int(marker_id),
            "corners": [[float(x), float(y)] for x, y in pts],
        })
    return out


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
