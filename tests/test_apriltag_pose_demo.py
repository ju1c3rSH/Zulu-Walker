from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
import yaml

from apps.apriltag_pose.logic import (
    CameraIntrinsics,
    PoseSmoother,
    TagPose,
    compute_tracking_roi,
    detect_apriltags,
    draw_debug_hud,
    draw_pose_overlay,
    make_aruco_detector,
    solve_apriltag_pose,
)
from framework.runtime import (
    DomainContext,
    DomainRunner,
    DomainSupervisor,
    build_runtime_plan,
)
from tools.apriltag_screen import render_tag_canvas

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _rot_x(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(deg: float) -> np.ndarray:
    r = math.radians(deg)
    c, s = math.cos(r), math.sin(r)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _render_synthetic_tag_view(
    *,
    tag_id: int,
    tag_size_mm: float,
    intrinsics: CameraIntrinsics,
    width: int,
    height: int,
    tvec_mm: tuple[float, float, float],
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> np.ndarray:
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    src_px = 400
    marker = cv2.aruco.generateImageMarker(dictionary, tag_id, src_px)
    src_bgr = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)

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
    rot_cam = _rot_z(roll_deg) @ _rot_y(yaw_deg) @ _rot_x(pitch_deg) @ np.diag([1.0, -1.0, -1.0])
    rvec, _ = cv2.Rodrigues(rot_cam)
    tvec = np.array(tvec_mm, dtype=np.float64).reshape(3, 1)
    dst_pts, _ = cv2.projectPoints(obj_pts, rvec, tvec, intrinsics.matrix(), intrinsics.dist())
    dst_pts = dst_pts.reshape(4, 2).astype(np.float32)

    src_pts = np.array(
        [
            [0.0, 0.0],
            [src_px - 1.0, 0.0],
            [src_px - 1.0, src_px - 1.0],
            [0.0, src_px - 1.0],
        ],
        dtype=np.float32,
    )
    h_mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    canvas = np.full((height, width, 3), 240, dtype=np.uint8)
    warped = cv2.warpPerspective(
        src_bgr,
        h_mat,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(240, 240, 240),
    )
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.round(dst_pts).astype(np.int32), 255)
    canvas[mask > 0] = warped[mask > 0]
    return canvas


def test_synthetic_apriltag_detect_and_pose_accuracy() -> None:
    width, height = 640, 480
    tag_size_mm = 80.0
    intr = CameraIntrinsics.from_fov(width, height, hfov_deg=65.0)
    gt_t = (110.0, -45.0, 520.0)
    gt_yaw, gt_pitch, gt_roll = 18.0, -10.0, 12.0

    img = _render_synthetic_tag_view(
        tag_id=7,
        tag_size_mm=tag_size_mm,
        intrinsics=intr,
        width=width,
        height=height,
        tvec_mm=gt_t,
        yaw_deg=gt_yaw,
        pitch_deg=gt_pitch,
        roll_deg=gt_roll,
    )

    detector = make_aruco_detector("tag36h11")
    tags = detect_apriltags(img, detector)
    assert len(tags) == 1
    assert tags[0]["tag_id"] == 7

    pose = solve_apriltag_pose(tags[0]["corners"], tag_size_mm, intr, tag_id=7, frame_serial=42)
    assert pose.frame_serial == 42
    assert math.isclose(pose.x_mm, gt_t[0], abs_tol=6.0)
    assert math.isclose(pose.y_mm, gt_t[1], abs_tol=6.0)
    assert math.isclose(pose.z_mm, gt_t[2], abs_tol=12.0)

    gt_dist = math.sqrt(sum(v * v for v in gt_t))
    gt_az = math.degrees(math.atan2(gt_t[0], gt_t[2]))
    gt_el = math.degrees(math.atan2(-gt_t[1], math.hypot(gt_t[0], gt_t[2])))
    assert math.isclose(pose.distance_mm, gt_dist, abs_tol=12.0)
    assert math.isclose(pose.azimuth_deg, gt_az, abs_tol=1.0)
    assert math.isclose(pose.elevation_deg, gt_el, abs_tol=1.0)
    assert math.isclose(pose.yaw_deg, gt_yaw, abs_tol=4.0)
    assert math.isclose(pose.pitch_deg, gt_pitch, abs_tol=4.0)
    assert math.isclose(pose.roll_deg, gt_roll, abs_tol=3.0)

    rendered = draw_pose_overlay(img.copy(), tags[0]["corners"], pose, intr, tag_size_mm)
    draw_debug_hud(rendered, [pose], fps=30.0, frame_serial=42, family="tag36h11", tag_size_mm=tag_size_mm)
    assert rendered.shape == img.shape

    empty_hud = draw_debug_hud(img.copy(), [], fps=30.0, frame_serial=43, family="tag36h11", tag_size_mm=tag_size_mm)
    assert empty_hud.shape == img.shape


def test_pose_smoother_wraparound_and_validation() -> None:
    with pytest.raises(ValueError):
        PoseSmoother(alpha=0.0)

    smoother = PoseSmoother(alpha=0.5)
    p1 = TagPose(
        tag_id=1, frame_serial=1, x_mm=0.0, y_mm=0.0, z_mm=500.0, distance_mm=500.0,
        azimuth_deg=0.0, elevation_deg=0.0, yaw_deg=179.0, pitch_deg=0.0, roll_deg=-179.0,
        rvec=(0.0, 0.0, 0.0), tvec=(0.0, 0.0, 500.0),
    )
    p2 = TagPose(
        tag_id=1, frame_serial=2, x_mm=20.0, y_mm=0.0, z_mm=500.0, distance_mm=500.4,
        azimuth_deg=2.0, elevation_deg=0.0, yaw_deg=-179.0, pitch_deg=0.0, roll_deg=179.0,
        rvec=(0.0, 0.0, 0.0), tvec=(20.0, 0.0, 500.0),
    )
    assert smoother.update(p1) == p1
    s2 = smoother.update(p2)
    assert math.isclose(s2.x_mm, 10.0, abs_tol=1e-6)
    assert math.isclose(abs(s2.yaw_deg), 180.0, abs_tol=1e-6)
    assert math.isclose(abs(s2.roll_deg), 180.0, abs_tol=1e-6)


@pytest.mark.parametrize(
    "rel_path",
    [
        "apps/apriltag_pose/config.maixcam2.yaml",
        "apps/apriltag_pose/config.windows.yaml",
    ],
)
def test_apriltag_configs_validate_runtime_plan(rel_path: str) -> None:
    cfg_path = _REPO_ROOT / rel_path
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    plan = build_runtime_plan(cfg)
    assert "core" in plan.domains
    assert "vision" in plan.domains
    assert "apriltag_pose" in [m.name for m in plan.modules_by_domain["core"]]
    assert "apriltag_vision" in [m.name for m in plan.modules_by_domain["vision"]]


def test_apriltag_pose_module_runs_in_domain_runner() -> None:
    width, height = 640, 480
    tag_size_mm = 80.0
    intr = CameraIntrinsics.from_fov(width, height, hfov_deg=65.0)
    img = _render_synthetic_tag_view(
        tag_id=3,
        tag_size_mm=tag_size_mm,
        intrinsics=intr,
        width=width,
        height=height,
        tvec_mm=(0.0, 0.0, 450.0),
    )
    tags = detect_apriltags(img, make_aruco_detector("tag36h11"))
    assert len(tags) == 1

    cfg: dict[str, Any] = {
        "platform": "mock",
        "display_enabled": False,
        "domains": {
            "core": {
                "mode": "in_process",
                "tick_hz": 100,
                "resources": [],
                "channels": {
                    "tag_obs": {"kind": "slot", "codec": "json", "bytes": 4096},
                    "tag_pose": {"kind": "slot", "codec": "json", "bytes": 2048},
                },
            }
        },
        "modules": [
            {"id": "apriltag_pose", "domain": "core"},
        ],
        "links": [
            {"channel": "tag_obs", "writers": "core", "readers": "apriltag_pose"},
            {"channel": "tag_pose", "writers": "apriltag_pose", "readers": "core"},
        ],
        "apriltag": {
            "family": "tag36h11",
            "tag_size_mm": tag_size_mm,
            "hfov_deg": 65.0,
            "ema_alpha": 1.0,
            "log_interval_s": 10.0,
            "show_window": False,
        },
    }
    plan = build_runtime_plan(cfg)

    sup = DomainSupervisor(plan)
    try:
        core_reg = sup.registry_for("core")
        obs_writer = core_reg.slot_writer("tag_obs")
        pose_reader = core_reg.slot_reader("tag_pose")

        core_descs = list(plan.modules_by_domain["core"])
        runner = DomainRunner(plan.domains["core"], core_descs)
        runner.setup(
            DomainContext(domain_name="core", machine=object(), config=cfg),
            channel_resolver=sup.registry_for,
        )
        runner.start()
        try:
            obs_writer.publish(
                {
                    "frame_serial": 1,
                    "frame_width": width,
                    "frame_height": height,
                    "vision_fps": 30.0,
                    "tags": tags,
                }
            )
            assert runner.step_once() is True
            snap = pose_reader.read(0)
            assert snap is not None
            assert snap.value["tag_id"] == 3
            assert math.isclose(snap.value["z_mm"], 450.0, abs_tol=12.0)
        finally:
            runner.stop()
    finally:
        sup.stop_all()


def test_screen_target_canvas_roundtrip_detection() -> None:
    canvas = render_tag_canvas(
        tag_id=12,
        tag_px=260,
        canvas_w=800,
        canvas_h=600,
        family="tag36h11",
        offset_x=40,
        offset_y=-20,
        angle_deg=15.0,
    )
    assert canvas.shape == (600, 800, 3)
    assert int(canvas[0, 0, 0]) == 255
    tags = detect_apriltags(canvas, make_aruco_detector("tag36h11"))
    assert len(tags) == 1
    assert tags[0]["tag_id"] == 12


@pytest.mark.parametrize("detect_scale,is_rgb", [(0.5, False), (0.5, True)])
def test_downscaled_detection_preserves_pnp_accuracy(detect_scale: float, is_rgb: bool) -> None:
    width, height = 640, 480
    tag_size_mm = 80.0
    intr = CameraIntrinsics.from_fov(width, height, hfov_deg=65.0)
    gt_t = (110.0, -45.0, 520.0)
    img = _render_synthetic_tag_view(
        tag_id=7,
        tag_size_mm=tag_size_mm,
        intrinsics=intr,
        width=width,
        height=height,
        tvec_mm=gt_t,
        yaw_deg=18.0,
        pitch_deg=-10.0,
        roll_deg=12.0,
    )
    src = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if is_rgb else img
    tags = detect_apriltags(
        src,
        make_aruco_detector("tag36h11"),
        detect_scale=detect_scale,
        is_rgb=is_rgb,
        refine_subpix=True,
    )
    assert len(tags) == 1
    assert tags[0]["tag_id"] == 7
    pose = solve_apriltag_pose(tags[0]["corners"], tag_size_mm, intr, tag_id=7)
    assert math.isclose(pose.x_mm, gt_t[0], abs_tol=6.0)
    assert math.isclose(pose.y_mm, gt_t[1], abs_tol=6.0)
    assert math.isclose(pose.z_mm, gt_t[2], abs_tol=12.0)

    with pytest.raises(ValueError):
        detect_apriltags(img, make_aruco_detector("tag36h11"), detect_scale=0.0)


def test_roi_tracking_and_miss_fallback() -> None:
    width, height = 640, 480
    tag_size_mm = 80.0
    intr = CameraIntrinsics.from_fov(width, height, hfov_deg=65.0)
    img = _render_synthetic_tag_view(
        tag_id=7,
        tag_size_mm=tag_size_mm,
        intrinsics=intr,
        width=width,
        height=height,
        tvec_mm=(110.0, -45.0, 520.0),
    )
    det = make_aruco_detector("tag36h11", fast_mode=True)
    tags_full = detect_apriltags(img, det, detect_scale=0.35, refine_subpix=True)
    assert len(tags_full) == 1
    roi = compute_tracking_roi(tags_full, width, height)
    assert roi is not None

    tags_roi = detect_apriltags(img, det, detect_scale=0.35, refine_subpix=True, roi=roi)
    assert len(tags_roi) == 1
    pose = solve_apriltag_pose(tags_roi[0]["corners"], tag_size_mm, intr, tag_id=7)
    assert math.isclose(pose.x_mm, 110.0, abs_tol=6.0)
    assert math.isclose(pose.z_mm, 520.0, abs_tol=12.0)

    tags_miss_fallback = detect_apriltags(img, det, detect_scale=0.35, refine_subpix=True, roi=(0, 0, 120, 120))
    assert len(tags_miss_fallback) == 1
    assert tags_miss_fallback[0]["tag_id"] == 7
