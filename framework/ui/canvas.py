"""Platform-neutral drawing protocol in panel pixels.

Colors cross as ``(r, g, b)`` ints; backends convert to native types before C++
calls (MaixPy raises TypeError on raw tuples). Text ``size`` is requested line
height in pixels, calibrated per backend.
"""

from __future__ import annotations

from typing import Protocol, Tuple, runtime_checkable

Rgb = Tuple[int, int, int]
Point = Tuple[int, int]
Size = Tuple[int, int]


@runtime_checkable
class Canvas(Protocol):
    """Drawing primitives + text measurement in panel coordinates; not thread-safe."""

    def size(self) -> Size:
        """Width and height of the drawing surface, in panel pixels."""
        ...

    def rect(self, x: int, y: int, w: int, h: int, color: Rgb,
             fill: bool = False, width: int = 1) -> None:
        """Axis-aligned rectangle; ``fill`` ignores ``width``."""
        ...

    def line(self, x1: int, y1: int, x2: int, y2: int, color: Rgb,
             width: int = 1) -> None:
        """Straight segment between two points."""
        ...

    def circle(self, x: int, y: int, r: int, color: Rgb,
               fill: bool = False, width: int = 1) -> None:
        """Circle centred on (x, y)."""
        ...

    def text(self, x: int, y: int, text: str, size: int, color: Rgb) -> None:
        """Draw *text* with its top-left corner at (x, y)."""
        ...

    def text_size(self, text: str, size: int) -> Size:
        """Measured (width, height) of *text* at the same ``size`` as text()."""
        ...


def scale_for(size: int, reference_px: int) -> float:
    """Font scale for requested pixel height, clamped above 0.05."""
    return max(float(size) / float(reference_px), 0.05)


def fit_size(canvas: Canvas, text: str, max_width: int, size: int,
             min_size: int = 10) -> int:
    """Shrink *size* down to *min_size* until *text* fits *max_width*."""
    s = int(size)
    while s > min_size and canvas.text_size(text, s)[0] > max_width:
        s -= 1
    return s


def draw_fitted(canvas: Canvas, rect, text: str, size: int, color: Rgb,
                pad: int = 4, min_size: int = 10) -> None:
    """Centre *text* inside *rect*, shrinking when wider than ``rect.w - 2 * pad``."""
    s = fit_size(canvas, text, rect.w - 2 * pad, size, min_size)
    tw, th = canvas.text_size(text, s)
    canvas.text(rect.x + max(pad, (rect.w - tw) // 2),
                rect.y + max(0, (rect.h - th) // 2), text, s, color)
