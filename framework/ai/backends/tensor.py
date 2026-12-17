"""Tensor-pipeline backend adapter (Track B: onnxruntime / ncnn / rknn_lite).

Reuses ``framework/inference/ops.py`` and ``framework/inference/engines/``
without duplicating preprocessing or decoding kernels, and exposes the clean
``DetectorTask`` / ``InferResult`` contract to ``ModelManager``.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from framework.ai.config import ModelSpec
from framework.ai.tasks import TaskInterface
from framework.ai.types import (
    AIError,
    ColorOrder,
    ContractError,
    Detection,
    E_BACKEND_UNAVAILABLE,
    E_CONTRACT_MISSING,
    E_ENGINE_UNAVAILABLE,
    E_INFER_FAILED,
    E_INVALID_INPUT,
    E_TASK_UNSUPPORTED,
    FramePacket,
    HARD_ERROR_CODES,
    InferResult,
    Keypoint,
    ManifestError,
    ModelConfigError,
    ModelMeta,
    TaskUnsupportedError,
)
from framework.inference import ops
from framework.inference.manifest import check_artifact_against_config, load_manifest
from framework.inference.registry import resolve_engine
from framework.inference.runtime import FrameSpec, ModelRuntime

__all__ = [
    "TensorDetector",
    "build_tensor_task",
]


def _resolve_input_color(manifest_color: str) -> ColorOrder:
    if manifest_color == "rgb":
        return "rgb"
    if manifest_color == "bgr":
        return "bgr"
    return "bgr"


class TensorDetector:
    """``DetectorTask`` backed by ``ModelRuntime`` + ``InferenceEngine`` + ``ops``."""

    def __init__(self, spec: ModelSpec, runtime: ModelRuntime) -> None:
        self._spec = spec
        self._runtime = runtime
        canonical = runtime.canonical
        input_size = canonical.target_size if canonical is not None else (0, 0)
        self._input_color: ColorOrder = _resolve_input_color(
            canonical.color if canonical is not None else "bgr"
        )
        self._main_out = runtime.artifact.io.main_output
        params = runtime.params
        self._default_conf = float(spec.params.get("conf_th", params.get("conf_th", 0.3)))
        self._default_iou = float(spec.params.get("iou_th", params.get("iou_th", 0.4)))
        self._output_layout = str(params.get("output_layout", "auto"))
        self._score_activation = str(params.get("score_activation", "none"))
        self._meta = ModelMeta(
            name=spec.name,
            task="detect",
            family=runtime.family or spec.family,
            backend=spec.backend,
            input_size=input_size,
            labels=tuple(runtime.labels),
            extra={"model_path": spec.model, "manifest": spec.manifest},
        )

    @property
    def meta(self) -> ModelMeta:
        return self._meta

    def warmup(self) -> None:
        w, h = self._meta.input_size
        if w <= 0 or h <= 0:
            w, h = 64, 64
        dummy = np.zeros((h, w, 3), dtype=np.uint8)
        self.detect(FramePacket(data=dummy, color=self._input_color))

    def close(self) -> None:
        self._runtime.engine.unload()

    def detect(
        self,
        frame: FramePacket | np.ndarray,
        *,
        conf_th: float = 0.3,
        iou_th: float = 0.4,
    ) -> InferResult[tuple[Detection, ...]]:
        started = time.perf_counter()
        if not self._meta.labels:
            raise ModelConfigError(
                f"model '{self._meta.name}' has no label list",
                E_CONTRACT_MISSING,
            )

        try:
            packet = FramePacket.coerce(frame)
            w, h = packet.size
            if w <= 0 or h <= 0:
                return InferResult.failure(
                    (),
                    model=self._meta.name,
                    error_code=E_INVALID_INPUT,
                    error_message="frame has no measurable size",
                )
            arr = packet.as_numpy(self._input_color, contiguous=True)
            pre = self._runtime.preprocess(arr)
            outputs = self._runtime.engine.run(pre.inputs)
        except AIError as exc:
            if exc.code in HARD_ERROR_CODES:
                raise
            return InferResult.failure(
                (),
                model=self._meta.name,
                error_code=exc.code,
                error_message=str(exc),
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        except Exception as exc:
            return InferResult.failure(
                (),
                model=self._meta.name,
                error_code=E_INFER_FAILED,
                error_message=f"tensor inference failed: {exc}",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        if self._main_out not in outputs:
            raise ContractError(
                f"engine output missing primary logical tensor '{self._main_out}'",
                "E_OUTPUT_LAYOUT_MISMATCH",
            )

        eff_conf = float(conf_th if conf_th is not None else self._default_conf)
        eff_iou = float(iou_th if iou_th is not None else self._default_iou)

        try:
            decoded = ops.decode_yolo(
                outputs[self._main_out],
                list(self._meta.labels),
                pre.transform,
                conf_th=eff_conf,
                iou_th=eff_iou,
                output_layout=self._output_layout,
                score_activation=self._score_activation,
            )
        except ValueError as exc:
            raise ContractError(
                f"model output does not match YOLO layout: {exc}",
                "E_OUTPUT_LAYOUT_MISMATCH",
            ) from exc
        labels = self._meta.labels
        results = tuple(
            Detection(
                x=int(d.x),
                y=int(d.y),
                w=int(d.w),
                h=int(d.h),
                class_id=int(d.class_id),
                score=float(d.score),
                label=d.label or (labels[d.class_id] if 0 <= d.class_id < len(labels) else ""),
                angle=d.angle,
                keypoints=tuple(
                    Keypoint(x=k.x, y=k.y, score=k.score, id=k.id)
                    for k in d.keypoints
                ),
            )
            for d in decoded
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        return InferResult.success(results, model=self._meta.name, latency_ms=latency_ms)


def build_tensor_task(spec: ModelSpec) -> TaskInterface:
    """Build a ``TensorDetector`` from ``spec`` and its ``manifest.yaml``."""
    if spec.task != "detect":
        raise TaskUnsupportedError(
            f"tensor backend currently supports task='detect', got '{spec.task}'",
            E_TASK_UNSUPPORTED,
        )
    if not spec.manifest:
        raise ManifestError(
            f"model '{spec.name}' on backend '{spec.backend}' requires a manifest path",
            E_CONTRACT_MISSING,
        )

    manifest = load_manifest(spec.manifest)
    artifact = check_artifact_against_config(manifest, spec.backend, spec.model)
    try:
        engine = resolve_engine(spec.backend)
    except ModelConfigError as exc:
        if exc.code == E_ENGINE_UNAVAILABLE:
            raise ModelConfigError(str(exc), E_BACKEND_UNAVAILABLE) from exc
        raise

    # Tell ModelRuntime our FramePacket feeds the exact channel order declared by
    # the manifest so _convert_frame stays a no-op and FramePacket converts once.
    input_color = _resolve_input_color(manifest.frame_color)
    runtime = ModelRuntime(
        engine,
        artifact,
        manifest=manifest,
        frame_spec=FrameSpec(color=input_color, dtype="uint8", layout="hwc"),
        runtime_options=dict(spec.runtime),
    )
    return TensorDetector(spec, runtime)
