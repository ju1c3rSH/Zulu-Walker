from __future__ import annotations

import argparse
import math
import time

import cv2
import numpy as np

_APRILTAG_DICTS = {
    "tag36h11": cv2.aruco.DICT_APRILTAG_36h11,
    "tag25h9": cv2.aruco.DICT_APRILTAG_25h9,
    "tag16h5": cv2.aruco.DICT_APRILTAG_16h5,
}

_MOTION_MODES = ("STATIC", "HORIZONTAL", "CIRCLE")


def render_tag_canvas(
    tag_id: int,
    tag_px: int,
    canvas_w: int,
    canvas_h: int,
    *,
    family: str = "tag36h11",
    offset_x: int = 0,
    offset_y: int = 0,
    angle_deg: float = 0.0,
    quiet_zone_cells: int = 2,
) -> np.ndarray:
    if family not in _APRILTAG_DICTS:
        raise ValueError(f"Unsupported family {family!r}; expected {sorted(_APRILTAG_DICTS)}")
    if tag_px < 40:
        raise ValueError(f"tag_px must be >= 40, got {tag_px}")
    if canvas_w <= 0 or canvas_h <= 0:
        raise ValueError(f"Invalid canvas dimensions: {canvas_w}x{canvas_h}")

    dictionary = cv2.aruco.getPredefinedDictionary(_APRILTAG_DICTS[family])
    marker = cv2.aruco.generateImageMarker(dictionary, int(tag_id), int(tag_px))

    cell_px = max(1, int(round(tag_px / 8.0)))
    pad = cell_px * max(1, int(quiet_zone_cells))
    bordered = cv2.copyMakeBorder(marker, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    patch = cv2.cvtColor(bordered, cv2.COLOR_GRAY2BGR)

    if abs(angle_deg) > 1e-3:
        ph, pw = patch.shape[:2]
        rot_m = cv2.getRotationMatrix2D((pw * 0.5, ph * 0.5), float(angle_deg), 1.0)
        cos_a = abs(rot_m[0, 0])
        sin_a = abs(rot_m[0, 1])
        new_w = int(math.ceil(ph * sin_a + pw * cos_a))
        new_h = int(math.ceil(ph * cos_a + pw * sin_a))
        rot_m[0, 2] += (new_w * 0.5) - (pw * 0.5)
        rot_m[1, 2] += (new_h * 0.5) - (ph * 0.5)
        patch = cv2.warpAffine(
            patch,
            rot_m,
            (new_w, new_h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )

    canvas = np.full((canvas_h, canvas_w, 3), 255, dtype=np.uint8)
    ph, pw = patch.shape[:2]
    cx = (canvas_w // 2) + int(offset_x)
    cy = (canvas_h // 2) + int(offset_y)
    x0 = cx - (pw // 2)
    y0 = cy - (ph // 2)

    sx0 = max(0, -x0)
    sy0 = max(0, -y0)
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    copy_w = min(pw - sx0, canvas_w - dx0)
    copy_h = min(ph - sy0, canvas_h - dy0)
    if copy_w > 0 and copy_h > 0:
        canvas[dy0 : dy0 + copy_h, dx0 : dx0 + copy_w] = patch[sy0 : sy0 + copy_h, sx0 : sx0 + copy_w]

    return canvas


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Interactive AprilTag screen target for MaixCAM2 / webcam pose demos")
    p.add_argument("--family", default="tag36h11", choices=sorted(_APRILTAG_DICTS))
    p.add_argument("--tag-id", type=int, default=0)
    p.add_argument("--size-px", type=int, default=320)
    p.add_argument("--screen-ppi", type=float, default=96.0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    tag_id = max(0, int(args.tag_id))
    tag_px = max(60, int(args.size_px))
    ppi = max(20.0, float(args.screen_ppi))
    canvas_w = max(320, int(args.width))
    canvas_h = max(240, int(args.height))

    motion_idx = 0
    roll_enabled = False
    fullscreen = False
    win = "AprilTag Screen Target"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, canvas_w, canvas_h)

    t0 = time.monotonic()
    try:
        while True:
            t = time.monotonic() - t0
            mode = _MOTION_MODES[motion_idx]
            max_dx = max(0, (canvas_w - tag_px) // 3)
            max_dy = max(0, (canvas_h - tag_px) // 4)
            if mode == "HORIZONTAL":
                ox = int(max_dx * math.sin(t * 1.1))
                oy = 0
            elif mode == "CIRCLE":
                ox = int(max_dx * 0.7 * math.cos(t * 0.9))
                oy = int(max_dy * 0.7 * math.sin(t * 0.9))
            else:
                ox, oy = 0, 0

            angle_deg = 25.0 * math.sin(t * 1.2) if roll_enabled else 0.0
            frame = render_tag_canvas(
                tag_id=tag_id,
                tag_px=tag_px,
                canvas_w=canvas_w,
                canvas_h=canvas_h,
                family=args.family,
                offset_x=ox,
                offset_y=oy,
                angle_deg=angle_deg,
            )

            est_mm = tag_px * 25.4 / ppi
            hud = (
                f"{args.family} ID:{tag_id}  Size:{tag_px}px (~{est_mm:.1f}mm @{ppi:.0f}ppi)  "
                f"Mode:{mode}  Roll:{'ON' if roll_enabled else 'OFF'}"
            )
            keys = "[+/-] Size  [n/p] ID  [m] Motion  [r] Roll  [f] Fullscreen  [q/ESC] Quit"
            cv2.putText(frame, hud, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 2)
            cv2.putText(frame, keys, (16, canvas_h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 1)

            cv2.imshow(win, frame)
            key = cv2.waitKey(16) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("+"), ord("=")):
                tag_px = min(min(canvas_w, canvas_h) - 80, tag_px + 20)
            elif key in (ord("-"), ord("_")):
                tag_px = max(60, tag_px - 20)
            elif key == ord("n"):
                tag_id += 1
            elif key == ord("p"):
                tag_id = max(0, tag_id - 1)
            elif key == ord("m"):
                motion_idx = (motion_idx + 1) % len(_MOTION_MODES)
            elif key == ord("r"):
                roll_enabled = not roll_enabled
            elif key == ord("f"):
                fullscreen = not fullscreen
                prop = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, prop)
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
