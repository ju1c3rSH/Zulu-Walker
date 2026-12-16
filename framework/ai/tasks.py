"""Task protocols exposed by backends and consumed by ModelManager callers."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from framework.ai.types import (
    ClassScore,
    Detection,
    FramePacket,
    InferResult,
    ModelMeta,
)

__all__ = [
    "ClassifierTask",
    "DetectorTask",
    "TaskInterface",
]


@runtime_checkable
class TaskInterface(Protocol):
    """Minimal shared base for all loaded model task instances."""

    @property
    def meta(self) -> ModelMeta:
        ...

    def warmup(self) -> None:
        ...

    def close(self) -> None:
        ...


@runtime_checkable
class DetectorTask(TaskInterface, Protocol):
    """Object detection contract returning source-frame detections."""

    def detect(
        self,
        frame: FramePacket | np.ndarray,
        *,
        conf_th: float = 0.3,
        iou_th: float = 0.4,
    ) -> InferResult[tuple[Detection, ...]]:
        ...


@runtime_checkable
class ClassifierTask(TaskInterface, Protocol):
    """Image classification contract returning sorted class scores."""

    def classify(
        self,
        frame: FramePacket | np.ndarray,
        *,
        top_k: int = 5,
    ) -> InferResult[tuple[ClassScore, ...]]:
        ...
