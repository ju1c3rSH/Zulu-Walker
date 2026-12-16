# -*- coding: utf-8 -*-
"""LazyFrame: defer ``maix.image.image2cv(..., copy=True)`` until pixel access.

Metadata (``shape``, ``ndim``, ``dtype``, ``size``) uses raw dimensions at
zero cost; C++ paths read ``camera.last_raw`` directly without copying.
OpenCV Python bindings reject non-ndarray proxies, so cv2 callers must invoke
``.numpy()`` or ``.copy()``.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np


class LazyFrame:
    """Read-only proxy wrapping a raw maix Image and converter as a BGR ndarray."""

    __slots__ = ("_raw", "_convert", "_numpy", "_shape", "_converted")

    def __init__(self, raw, convert: Callable[[object], np.ndarray],
                 shape_hw: Optional[tuple] = None) -> None:
        self._raw = raw
        self._convert = convert        # convert(raw) -> BGR ndarray
        self._numpy: Optional[np.ndarray] = None
        self._shape = shape_hw         # (h, w) from raw metadata, zero-copy
        self._converted = False

    # ---- Metadata: zero-copy, no conversion ----

    @property
    def shape(self):
        h, w = self._shape if self._shape else (0, 0)
        return (h, w, 3)

    @property
    def ndim(self) -> int:
        return 3

    @property
    def dtype(self):
        return np.dtype(np.uint8)

    @property
    def size(self) -> int:
        h, w = self._shape if self._shape else (0, 0)
        return h * w * 3

    # ---- Pixel access: trigger one conversion and cache ----

    def copy(self) -> np.ndarray:
        """Return an independent ndarray copy (required by cv2 callers such as the tuner)."""
        return self.numpy().copy()

    def numpy(self) -> np.ndarray:
        """Return the real BGR ndarray (first call converts, later calls hit the cache)."""
        if not self._converted:
            self._converted = True
            try:
                arr = self._convert(self._raw)
            except Exception:
                # A conversion error also degrades to an empty array: "no pixels"
                # must not abort the frame (the task-level try logs and drops it).
                arr = None
            if arr is None:
                # Empty array instead of an exception: shape[:2] and slicing stay
                # safe, meaning "no pixels available for this frame".
                arr = np.zeros((0, 0, 3), np.uint8)
            self._numpy = arr
            # Correct shape from the real size when available (the initial value
            # may have been estimated or missing).
            if self._shape is None and arr.ndim == 3:
                self._shape = (arr.shape[0], arr.shape[1])
        return self._numpy

    def __array__(self, dtype=None):
        arr = self.numpy()
        return arr.astype(dtype) if dtype is not None else arr

    def __getitem__(self, item):
        return self.numpy()[item]

    def __iter__(self):
        return iter(self.numpy())

    def __len__(self) -> int:
        h, _w = self._shape if self._shape else (0, 0)
        return h

    def __repr__(self) -> str:
        h, w = self._shape if self._shape else (0, 0)
        return f"<LazyFrame {w}x{h} converted={self._converted}>"

    # ---- Constructors ----

    @classmethod
    def for_raw(cls, raw, convert: Callable[[object], np.ndarray],
                fallback: Optional[np.ndarray] = None,
                shape_hw: Optional[tuple] = None):
        """Return a LazyFrame when raw and convert exist, else the fallback.

        ``fallback`` is what would have been returned without maix (usually None,
        or an already-converted ndarray). Linux/mock platforms never construct
        this class, preserving their original ``read()`` behaviour.
        """
        if raw is None or convert is None:
            return fallback
        return cls(raw, convert, shape_hw=shape_hw)
