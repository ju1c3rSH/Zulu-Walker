"""FrameSink implementations shared by every Maix platform.

Threadless by contract: the main loop pushes the latest composed frame and
pumps flush() once per tick. The sink owns presentation policy - fps limit,
unchanged-frame skip, CMM pressure gate - and nothing else.
"""

from __future__ import annotations

import time
from typing import Optional


class MaixLcdSink:
    """Presents composed frames via the platform display.

    ``pressure_check`` optionally gates presentation on system memory
    pressure (SysInfo snapshot on MaixCAM2); a True result skips one flush.
    """

    def __init__(self, display, interval_ms: Optional[float] = None,
                 pressure_check=None, pressure_interval_s: float = 1.0,
                 fps_limit: Optional[float] = None) -> None:
        """Configure a threadless LCD sink.

        ``interval_ms`` (0/None = unthrottled) gates ``show()`` cadence;
        ``pressure_check`` skips a flush when memory pressure triggers and is
        downsampled per ``pressure_interval_s`` to avoid per-tick syscalls.
        """
        self._disp = display
        self._min_interval = self._resolve_interval(interval_ms, fps_limit)
        self._pressure_check = pressure_check
        self._pressure_interval = max(0.0, float(pressure_interval_s))
        self._last_pressure_check = 0.0
        self._pressure = False
        self._latest = None
        self._shown = None
        self._latest_generation = None
        self._shown_generation = None
        self._last_presented = 0.0
        self._force_next = False

    @staticmethod
    def _resolve_interval(interval_ms: Optional[float],
                          fps_limit: Optional[float]) -> float:
        """Milliseconds (or legacy ``fps_limit``) -> seconds; malformed values fall back to 0.0."""
        if interval_ms is not None:
            try:
                return max(0.0, float(interval_ms)) / 1000.0
            except (TypeError, ValueError):
                return 0.0
        if fps_limit:
            try:
                rate = float(fps_limit)
            except (TypeError, ValueError):
                return 0.0
            return (1.0 / rate) if rate > 0 else 0.0
        return 0.0

    def set_interval_ms(self, interval_ms: Optional[float],
                        fps_limit: Optional[float] = None) -> None:
        """Retune the present cadence at runtime (0/None = unthrottled)."""
        self._min_interval = self._resolve_interval(interval_ms, fps_limit)

    @property
    def interval_ms(self) -> float:
        """Current present interval in milliseconds; 0 = unthrottled."""
        return self._min_interval * 1000.0

    def push(self, frame) -> None:
        """Store the newest frame (or composition). Cheap; overwrites unsent.

        A ``Composed`` carries the generation that produced it; when present
        it is what decides "have I shown this already", so the skip no longer
        depends on the composer handing back the same object.  A bare frame
        still works and falls back to the identity check.
        """
        if frame is None:
            return
        generation = getattr(frame, "generation", None)
        inner = getattr(frame, "frame", None)
        if generation is not None and inner is not None:
            self._latest_generation = generation
            frame = inner
        else:
            self._latest_generation = None
        self._latest = frame

    def reset(self) -> None:
        """Force the next non-None frame to present even when buffer identity repeats."""
        self._force_next = True

    def _under_pressure(self, now: float) -> bool:
        """Return cached pressure state, refreshing at most once per interval."""
        if self._pressure_check is None:
            return False
        if now - self._last_pressure_check >= self._pressure_interval:
            self._last_pressure_check = now
            try:
                self._pressure = bool(self._pressure_check())
            except Exception:
                self._pressure = False
        return self._pressure

    def flush(self) -> None:
        """Present the stored frame if due and content changed."""
        frame = self._latest
        if frame is None:
            return
        if not self._force_next:
            if self._latest_generation is not None:
                # The composer reuses one buffer, so identity would say
                # "unchanged" for genuinely new content after a reset; the
                # generation says it exactly.
                if self._latest_generation == self._shown_generation:
                    return
            elif frame is self._shown:
                # Composer reuses buffers across ticks; identical ref = unchanged content.
                return
        now = time.monotonic()
        if not self._force_next and now - self._last_presented < self._min_interval:
            return
        if self._under_pressure(now):
            return
        try:
            self._disp.show(frame)
            self._shown = frame
            self._shown_generation = self._latest_generation
            self._last_presented = now
            self._force_next = False
        except Exception:
            pass

    def close(self) -> None:
        # Display lifetime is owned by Machine.close(); nothing to release.
        pass
