from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence


def _field(det: Any, name: str, default: float = 0.0) -> float:
    if isinstance(det, Mapping):
        return float(det.get(name, default))
    return float(getattr(det, name, default))


def compute_tracking_error(
    detections: Sequence[Any],
    frame_width: int,
    frame_height: int,
) -> Optional[dict[str, float]]:
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError(f"Invalid frame dimensions: {frame_width}x{frame_height}")
    if not detections:
        return None
    best = max(detections, key=lambda d: _field(d, "score", 0.0))
    cx = _field(best, "x") + _field(best, "w") * 0.5
    cy = _field(best, "y") + _field(best, "h") * 0.5
    dx = (cx - frame_width * 0.5) / (frame_width * 0.5)
    dy = (cy - frame_height * 0.5) / (frame_height * 0.5)
    return {
        "dx": max(-1.0, min(1.0, dx)),
        "dy": max(-1.0, min(1.0, dy)),
        "score": _field(best, "score", 0.0),
    }
