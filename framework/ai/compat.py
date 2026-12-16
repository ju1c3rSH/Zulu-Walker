"""Compatibility adapter exposing ModelManager through the legacy AIInference protocol.

Used by ``Machine`` so existing HAL callers (``VisionManager``, HUD state,
legacy handlers) continue operating seamlessly during M1-M4 migration.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from framework.ai.config import ModelSpec
from framework.ai.manager import ModelManager
from framework.ai.tasks import DetectorTask
from framework.ai.types import (
    AIError,
    E_MODEL_NOT_LOADED,
    FramePacket,
    HARD_ERROR_CODES,
)
from framework.hal.interface.ai import Detection as LegacyDetection
from framework.hal.interface.ai import Keypoint as LegacyKeypoint

__all__ = ["ModelManagerAIAdapter"]


class ModelManagerAIAdapter:
    """Thin ``AIInference`` bridge backed by a ``ModelManager``."""

    def __init__(self, manager: ModelManager, *, default_backend: str = "") -> None:
        self._manager = manager
        self._default_backend = default_backend
        self._specs: dict[str, ModelSpec] = {}
        self._detector = manager.bind_detector()

    @property
    def manager(self) -> ModelManager:
        return self._manager

    @property
    def models(self) -> list[str]:
        return list(self._manager.models)

    @property
    def active_model(self) -> str:
        return self._manager.active_model

    @property
    def model_type(self) -> str:
        spec = self._specs.get(self._manager.active_model)
        return spec.model_type if spec is not None else ""

    @property
    def model_family(self) -> str:
        meta = self._manager.active_meta
        return meta.family if meta is not None else ""

    @property
    def loaded(self) -> bool:
        return self._manager.active_meta is not None

    @property
    def input_width(self) -> int:
        meta = self._manager.active_meta
        return meta.input_size[0] if meta is not None else 0

    @property
    def input_height(self) -> int:
        meta = self._manager.active_meta
        return meta.input_size[1] if meta is not None else 0

    @property
    def labels(self) -> list[str]:
        meta = self._manager.active_meta
        return list(meta.labels) if meta is not None else []

    @property
    def model_path(self) -> str:
        spec = self._specs.get(self._manager.active_model)
        return spec.model if spec is not None else ""

    @property
    def last_error_code(self) -> str:
        return self._manager.health().last_error_code

    @property
    def error_count(self) -> int:
        return self._manager.health().error_count

    @property
    def degraded(self) -> bool:
        return self._manager.health().degraded

    @property
    def infer_fps(self) -> float:
        active = self._manager.active_model
        if not active:
            return 0.0
        st = self._manager.stats(active).get(active)
        return st.infer_fps if st is not None else 0.0

    @property
    def infer_avg_ms(self) -> float:
        active = self._manager.active_model
        if not active:
            return 0.0
        st = self._manager.stats(active).get(active)
        return st.infer_avg_ms if st is not None else 0.0

    def add(
        self,
        nick_name: str,
        model_path: str,
        model_type: str = "auto",
        *,
        manifest_path: Optional[str] = None,
        runtime_options: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> bool:
        spec = ModelSpec(
            name=nick_name,
            model=model_path,
            task=str(kwargs.get("task", "detect")),
            manifest=manifest_path or "",
            family=model_type,
            backend=str(kwargs.get("backend") or self._default_backend),
            preload=bool(kwargs.get("preload", False)),
            warmup=bool(kwargs.get("warmup", False)),
            params=dict(kwargs.get("params") or {}),
            runtime=dict(runtime_options or {}),
            model_type=model_type,
        )
        self._manager.register(spec)
        self._specs[nick_name] = spec
        return True

    def remove(self, nick_name: str) -> None:
        self._manager.unregister(nick_name)
        self._specs.pop(nick_name, None)

    def switch(self, nick_name: str) -> bool:
        self._manager.switch(nick_name)
        return True

    def load(
        self,
        model_path: str,
        model_type: str = "auto",
        *,
        manifest_path: Optional[str] = None,
        nick_name: Optional[str] = None,
        runtime_options: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> bool:
        nick = nick_name or "default"
        self.add(
            nick,
            model_path,
            model_type=model_type,
            manifest_path=manifest_path,
            runtime_options=runtime_options,
            **kwargs,
        )
        return self.switch(nick)

    def unload(self) -> None:
        self._manager.unload()

    def detect(
        self,
        frame: Any,
        camera: Any = None,
        **kwargs: Any,
    ) -> list[LegacyDetection]:
        is_raw = bool(kwargs.pop("_raw", False))
        conf_th = float(kwargs.pop("conf_th", 0.3))
        iou_th = float(kwargs.pop("iou_th", 0.4))

        if isinstance(frame, FramePacket):
            packet = frame
        elif is_raw:
            packet = FramePacket(data=None, color="rgb", native=frame)
        elif camera is not None and getattr(camera, "last_raw", None) is not None:
            raw = camera.last_raw
            packet = FramePacket(
                data=frame if isinstance(frame, np.ndarray) else None,
                color="bgr",
                native=raw,
            )
        elif isinstance(frame, np.ndarray):
            packet = FramePacket(data=frame, color="bgr")
        else:
            packet = FramePacket(data=None, color="rgb", native=frame)

        try:
            res = self._detector.detect(packet, conf_th=conf_th, iou_th=iou_th)
        except AIError as exc:
            if exc.code in HARD_ERROR_CODES:
                raise
            return []

        if not res.ok:
            return []

        return [
            LegacyDetection(
                x=d.x,
                y=d.y,
                w=d.w,
                h=d.h,
                class_id=d.class_id,
                score=d.score,
                label=d.label,
                angle=d.angle,
                keypoints=[
                    LegacyKeypoint(x=k.x, y=k.y, score=k.score, id=k.id)
                    for k in d.keypoints
                ],
            )
            for d in res.data
        ]

    def __enter__(self) -> "ModelManagerAIAdapter":
        return self

    def __exit__(self, *args: Any) -> None:
        self._manager.close()
