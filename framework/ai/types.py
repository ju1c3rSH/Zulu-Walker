"""Core data types and error contracts for the lightweight AI layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Mapping, Optional, TypeVar

import numpy as np

from framework.hal.interface.ai import (
    AIError,
    ContractError,
    E_BACKEND_UNAVAILABLE,
    E_CONTRACT_MISSING,
    E_DIALECT_UNSUPPORTED,
    E_ENGINE_UNAVAILABLE,
    E_INFER_FAILED,
    E_INVALID_INPUT,
    E_MODEL_CONFLICT,
    E_MODEL_LOAD_FAILED,
    E_MODEL_NOT_LOADED,
    E_MODEL_TYPE_UNSUPPORTED,
    E_OUTPUT_LAYOUT_MISMATCH,
    E_SWITCH_TIMEOUT,
    E_TASK_UNSUPPORTED,
    ManifestError,
    ModelConfigError,
    ModelLoadError,
    SwitchTimeoutError,
    TaskUnsupportedError,
)

ColorOrder = Literal["rgb", "bgr", "gray"]
T = TypeVar("T")

__all__ = [
    "AIError",
    "ClassScore",
    "ColorOrder",
    "ContractError",
    "Detection",
    "E_BACKEND_UNAVAILABLE",
    "E_CONTRACT_MISSING",
    "E_DIALECT_UNSUPPORTED",
    "E_ENGINE_UNAVAILABLE",
    "E_INFER_FAILED",
    "E_INVALID_INPUT",
    "E_MODEL_CONFLICT",
    "E_MODEL_LOAD_FAILED",
    "E_MODEL_NOT_LOADED",
    "E_MODEL_TYPE_UNSUPPORTED",
    "E_OUTPUT_LAYOUT_MISMATCH",
    "E_SWITCH_TIMEOUT",
    "E_TASK_UNSUPPORTED",
    "FramePacket",
    "HARD_ERROR_CODES",
    "InferResult",
    "Keypoint",
    "ManagerHealth",
    "ManifestError",
    "ModelConfigError",
    "ModelLoadError",
    "ModelMeta",
    "ModelStats",
    "SwitchTimeoutError",
    "TaskUnsupportedError",
]

HARD_ERROR_CODES: frozenset[str] = frozenset(
    {
        E_BACKEND_UNAVAILABLE,
        E_ENGINE_UNAVAILABLE,
        E_CONTRACT_MISSING,
        E_DIALECT_UNSUPPORTED,
        E_TASK_UNSUPPORTED,
        E_MODEL_CONFLICT,
        E_MODEL_TYPE_UNSUPPORTED,
        E_OUTPUT_LAYOUT_MISMATCH,
    }
)

_CV2_COLOR_CONVERSIONS = {
    ("rgb", "bgr"): "COLOR_RGB2BGR",
    ("bgr", "rgb"): "COLOR_BGR2RGB",
    ("rgb", "gray"): "COLOR_RGB2GRAY",
    ("bgr", "gray"): "COLOR_BGR2GRAY",
    ("gray", "rgb"): "COLOR_GRAY2RGB",
    ("gray", "bgr"): "COLOR_GRAY2BGR",
}


def _convert_color(data: np.ndarray, src: ColorOrder, dst: ColorOrder) -> np.ndarray:
    """Convert an image array between rgb, bgr and gray with C-contiguous output."""
    if src == dst:
        return np.ascontiguousarray(data)

    import cv2

    if src == "gray" and data.ndim == 3 and data.shape[2] == 1:
        data = data[:, :, 0]
    elif src in ("rgb", "bgr") and (data.ndim != 3 or data.shape[2] != 3):
        raise AIError(
            f"cannot convert {src} frame with shape {data.shape} to {dst}",
            E_INVALID_INPUT,
        )

    attr_name = _CV2_COLOR_CONVERSIONS.get((src, dst))
    if attr_name is None:
        raise AIError(f"unsupported color conversion {src} -> {dst}", E_INVALID_INPUT)
    code = getattr(cv2, attr_name)
    converted = cv2.cvtColor(np.ascontiguousarray(data), code)
    return np.ascontiguousarray(converted)


@dataclass(slots=True)
class FramePacket:
    """Single-frame multi-view envelope passed across HAL and AI backends.

    The packet stays scoped to one frame tick: callers must not retain it
    across frames because ``native`` may wrap a recycled DMA camera buffer.
    """

    data: Optional[np.ndarray] = None
    color: ColorOrder = "bgr"
    native: Any = None
    frame_id: int = 0
    timestamp_ns: int = 0
    _views: dict[tuple[ColorOrder, bool], np.ndarray] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.color not in ("rgb", "bgr", "gray"):
            raise AIError(f"unsupported frame color '{self.color}'", E_INVALID_INPUT)
        if self.data is None and self.native is None:
            raise AIError("FramePacket requires at least one of data or native", E_INVALID_INPUT)

    @property
    def size(self) -> tuple[int, int]:
        """Return ``(width, height)`` or ``(0, 0)`` if no measurable frame exists."""
        shape = getattr(self.data, "shape", None)
        if shape is not None and len(shape) >= 2:
            return (int(shape[1]), int(shape[0]))
        w_fn = getattr(self.native, "width", None)
        h_fn = getattr(self.native, "height", None)
        if callable(w_fn) and callable(h_fn):
            return (int(w_fn()), int(h_fn()))
        return (0, 0)

    def as_numpy(
        self, target_color: ColorOrder = "bgr", *, contiguous: bool = True
    ) -> np.ndarray:
        """Return an ndarray in ``target_color``, avoiding copies when possible."""
        if self.data is None or getattr(self.data, "size", 0) == 0:
            raise AIError("frame data is empty", E_INVALID_INPUT)

        is_contig = bool(self.data.flags["C_CONTIGUOUS"])
        if self.color == target_color and (not contiguous or is_contig):
            return self.data

        key = (target_color, contiguous)
        cached = self._views.get(key)
        if cached is not None:
            return cached

        converted = _convert_color(self.data, self.color, target_color)
        self._views[key] = converted
        return converted

    @classmethod
    def coerce(
        cls,
        frame: "FramePacket | np.ndarray",
        *,
        default_color: ColorOrder = "bgr",
    ) -> "FramePacket":
        """Accept either a FramePacket or a raw ndarray."""
        if isinstance(frame, cls):
            return frame
        if isinstance(frame, np.ndarray):
            return cls(data=frame, color=default_color)
        raise AIError(
            f"expected FramePacket or np.ndarray, got {type(frame).__name__}",
            E_INVALID_INPUT,
        )


@dataclass(frozen=True, slots=True)
class ModelMeta:
    """Immutable metadata bound to one loaded task instance."""

    name: str
    task: str
    family: str
    backend: str
    input_size: tuple[int, int]
    labels: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Keypoint:
    """One predicted landmark in source frame pixel coordinates."""

    x: float
    y: float
    score: float = 0.0
    id: int = -1


@dataclass(frozen=True, slots=True)
class Detection:
    """Standard object detection payload in source frame pixel coordinates."""

    x: int
    y: int
    w: int
    h: int
    class_id: int
    score: float
    label: str = ""
    angle: float | None = None
    keypoints: tuple[Keypoint, ...] = ()


@dataclass(frozen=True, slots=True)
class ClassScore:
    """Standard classification prediction entry."""

    class_id: int
    score: float
    label: str = ""


@dataclass(frozen=True, slots=True)
class InferResult(Generic[T]):
    """Standard inference envelope distinguishing empty scenes from failures."""

    ok: bool
    data: T
    model: str
    latency_ms: float = 0.0
    error_code: str = ""
    error_message: str = ""

    @classmethod
    def success(
        cls, data: T, *, model: str, latency_ms: float = 0.0
    ) -> "InferResult[T]":
        return cls(ok=True, data=data, model=model, latency_ms=latency_ms)

    @classmethod
    def failure(
        cls,
        empty: T,
        *,
        model: str,
        error_code: str,
        error_message: str,
        latency_ms: float = 0.0,
    ) -> "InferResult[T]":
        return cls(
            ok=False,
            data=empty,
            model=model,
            latency_ms=latency_ms,
            error_code=error_code,
            error_message=error_message,
        )


@dataclass(frozen=True, slots=True)
class ModelStats:
    """Runtime statistics snapshot for one registered model."""

    name: str
    backend: str
    infer_count: int = 0
    infer_avg_ms: float = 0.0
    infer_fps: float = 0.0
    error_count: int = 0
    last_error_code: str = ""
    load_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class ManagerHealth:
    """Health snapshot exposed by ModelManager."""

    active_model: str
    state: str
    degraded: bool
    error_count: int
    last_error_code: str
    loaded_models: tuple[str, ...]
