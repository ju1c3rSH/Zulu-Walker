from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Optional

import numpy as np

from framework.hal.interface import (
    AIInference,
    Detection,
    frame_packet_for,
    frame_size,
)
from framework.hal.interface.ai import (
    AIError,
    E_INFER_FAILED,
    E_INVALID_INPUT,
    E_MODEL_NOT_LOADED,
    filter_detections,
)
from utils.log_util import log_print

from .registry import register_processor
from .base import Processor, VisionResult
from .handlers.registry import ModelHandlerRegistry

if TYPE_CHECKING:
    from framework.ai.manager import ModelManager
    from framework.ai.tasks import DetectorTask

logger = logging.getLogger(__name__)


@register_processor("AIInferenceProcessor")
class AIInferenceProcessor(Processor):
    """Run the AI backend and expose its detections as a VisionResult.

    Failures carry success=False and a stable error_code, so a broken backend
    is distinguishable from a scene that simply has no target.
    """

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._ai: Optional[AIInference] = None
        self._model_manager: Optional["ModelManager"] = None
        self._detector: Optional["DetectorTask"] = None
        self._handler = None
        # Monotonic timestamp of the last aggregate discard log.
        self._last_discard_log_ts: float = 0.0

    def set_ai(self, ai: AIInference) -> None:
        self._ai = ai

    def set_model_manager(self, manager: "ModelManager") -> None:
        self._model_manager = manager
        self._detector = manager.bind_detector()

    def set_detector(self, detector: "DetectorTask") -> None:
        self._detector = detector

    def _ensure_handler(self):
        if self._ai is not None:
            mt = self._ai.model_type
        elif self._model_manager is not None and self._model_manager.active_meta is not None:
            mt = self._model_manager.active_meta.family
        else:
            return None
        if self._handler is None or getattr(self._handler, "_model_type", None) != mt:
            handler_ai = self._ai
            if handler_ai is None and self._model_manager is not None:
                from framework.ai.compat import ModelManagerAIAdapter

                handler_ai = ModelManagerAIAdapter(self._model_manager)
            self._handler = ModelHandlerRegistry.get(mt, handler_ai)
            self._handler._model_type = mt
        return self._handler

    def process(
        self, frame: np.ndarray, context: dict = None
    ) -> VisionResult:
        if self._detector is not None:
            return self._process_with_detector(frame, context)

        if self._ai is None:
            return VisionResult(
                self.name, success=False,
                error_code=E_MODEL_NOT_LOADED,
                error_message="AI not available",
            )
        if not self._ai.loaded:
            return VisionResult(
                self.name, success=False,
                error_code=E_MODEL_NOT_LOADED,
                error_message="AI model not loaded",
            )
        if frame is None:
            return VisionResult(
                self.name, success=False,
                error_code=E_INVALID_INPUT,
                error_message="frame is None",
            )

        try:
            camera = (context or {}).get("camera")
            raw = getattr(camera, "last_raw", None)
            source = raw if raw is not None else frame
            w, h = frame_size(source)
            if w <= 0 or h <= 0:
                # An unmeasurable frame would make every box look like it sits
                # on the edge, so filtering would drop all of them and still
                # report success.  Refuse the frame instead.
                return VisionResult(
                    self.name, success=False,
                    error_code=E_INVALID_INPUT,
                    error_message="frame has no measurable size",
                )
            if raw is not None:
                detections = self._ai.detect(raw, _raw=True)
            else:
                detections = self._ai.detect(frame)
        except AIError as e:
            logger.error("AIInferenceProcessor detect failed [%s]: %s", e.code, e)
            return VisionResult(
                self.name, success=False,
                error_code=e.code,
                error_message=str(e),
            )
        except Exception as e:
            logger.error("AIInferenceProcessor detect failed [%s]: %s", E_INFER_FAILED, e)
            return VisionResult(
                self.name, success=False,
                error_code=E_INFER_FAILED,
                error_message=str(e),
            )

        return self._build_vision_result(
            detections,
            width=w,
            height=h,
            infer_fps=getattr(self._ai, "infer_fps", 0.0),
            infer_avg_ms=getattr(self._ai, "infer_avg_ms", 0.0),
            include_segments=True,
        )

    def _build_vision_result(
        self,
        detections: list[Detection],
        *,
        width: int,
        height: int,
        infer_fps: float,
        infer_avg_ms: float,
        model: str = "",
        include_segments: bool = False,
    ) -> VisionResult:
        """Apply business-level detection filtering and assemble a VisionResult."""
        pre_count = len(detections)
        discard_log: list[tuple[Detection, str]] = []
        filtered = filter_detections(
            detections,
            image_width=width,
            image_height=height,
            on_discard=lambda obj, reason: discard_log.append((obj, reason)),
        )
        reason_counts: dict[str, int] = {}
        for _obj, reason in discard_log:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1

        if discard_log:
            now = time.monotonic()
            if now - self._last_discard_log_ts >= 1.0:
                self._last_discard_log_ts = now
                detail = ", ".join(
                    f"{reason}={count}" for reason, count in sorted(reason_counts.items())
                )
                log_print(
                    f"filter_detections: {pre_count} -> {len(filtered)} "
                    f"(removed {len(discard_log)}: {detail})"
                )

        segment_dicts = []
        if include_segments:
            for d in filtered:
                if d.mask_stats is not None and d.mask_stats.area_px > 0:
                    segment_dicts.append({
                        "class_id": d.class_id,
                        "center_x": d.mask_stats.center_x,
                        "center_y": d.mask_stats.center_y,
                        "area_px": d.mask_stats.area_px,
                    })

        result_data = {
            "detections": filtered,
            "segments": segment_dicts,
            "infer_fps": infer_fps,
            "infer_avg_ms": infer_avg_ms,
            "discard_reasons": reason_counts,
        }
        if model:
            result_data["model"] = model
        return VisionResult(self.name, result_data=result_data, success=True)

    def draw_result(
        self, frame: np.ndarray, result: VisionResult
    ) -> np.ndarray:
        if not result.success:
            return frame

        detections = result.result_data.get("detections", [])
        if not detections:
            return frame

        handler = self._ensure_handler()
        if handler is None:
            return frame

        return handler.draw(frame, detections)

    def _process_with_detector(
        self, frame: np.ndarray, context: Optional[dict] = None
    ) -> VisionResult:
        camera = (context or {}).get("camera")
        packet = frame_packet_for(camera, frame)
        if packet is None:
            return VisionResult(
                self.name,
                success=False,
                error_code=E_INVALID_INPUT,
                error_message="frame is None",
            )
        w, h = packet.size
        if w <= 0 or h <= 0:
            return VisionResult(
                self.name,
                success=False,
                error_code=E_INVALID_INPUT,
                error_message="frame has no measurable size",
            )

        res = self._detector.detect(packet)
        if not res.ok:
            return VisionResult(
                self.name,
                success=False,
                error_code=res.error_code or E_INFER_FAILED,
                error_message=res.error_message,
            )

        detections = [
            Detection(
                x=d.x,
                y=d.y,
                w=d.w,
                h=d.h,
                class_id=d.class_id,
                score=d.score,
                label=d.label,
                angle=d.angle,
            )
            for d in res.data
        ]
        infer_fps = 0.0
        infer_avg_ms = res.latency_ms
        if self._model_manager is not None and res.model:
            st = self._model_manager.stats(res.model).get(res.model)
            if st is not None:
                infer_fps = st.infer_fps
                infer_avg_ms = st.infer_avg_ms or res.latency_ms

        return self._build_vision_result(
            detections,
            width=w,
            height=h,
            infer_fps=infer_fps,
            infer_avg_ms=infer_avg_ms,
            model=res.model,
        )

    def release(self) -> None:
        self._handler = None
