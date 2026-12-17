"""MaixPy / MaixCDK end-to-end backend adapter (Track A).

Directly adapts ``maix.nn`` task classes (``YOLO11``, ``YOLOv8``, ``YOLOv5``,
``Classifier``, ``HandLandmarks``) to ``DetectorTask`` / ``ClassifierTask``
without forcing end-to-end NPU pipelines through a tensor-only abstraction.

All ``maix.*`` imports remain lazy so the framework and unit tests run on
development hosts without firmware installed.
"""

from __future__ import annotations

import configparser
import importlib
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from framework.ai.config import ModelSpec
from framework.ai.tasks import TaskInterface
from framework.ai.types import (
    AIError,
    ClassScore,
    ColorOrder,
    ContractError,
    Detection,
    E_BACKEND_UNAVAILABLE,
    E_INFER_FAILED,
    E_INVALID_INPUT,
    E_MODEL_LOAD_FAILED,
    E_MODEL_NOT_LOADED,
    E_MODEL_TYPE_UNSUPPORTED,
    E_OUTPUT_LAYOUT_MISMATCH,
    E_TASK_UNSUPPORTED,
    FramePacket,
    InferResult,
    Keypoint,
    ModelConfigError,
    ModelLoadError,
    ModelMeta,
    TaskUnsupportedError,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BACKEND_ID",
    "MaixNnClassifier",
    "MaixNnDetector",
    "build_maix_nn_task",
    "parse_mud_metadata",
]

BACKEND_ID = "maix_nn"


@dataclass(frozen=True, slots=True)
class _FamilyEntry:
    cls_name: str
    task: str
    accepts_dual_buff: bool
    supports_keypoint_th: bool = False


# Verified against F:\MaixCDK\components\nn\include\maix_nn_*.hpp:
# HandLandmarks(model) takes no dual_buff parameter; YOLOv5.detect has no
# keypoint_th parameter.
_FAMILY_TABLE: dict[str, _FamilyEntry] = {
    "yolo11": _FamilyEntry("YOLO11", "detect", True, supports_keypoint_th=True),
    "yolov8": _FamilyEntry("YOLOv8", "detect", True, supports_keypoint_th=True),
    "yolov5": _FamilyEntry("YOLOv5", "detect", True, supports_keypoint_th=False),
    "hand_landmarks": _FamilyEntry("HandLandmarks", "detect", False, supports_keypoint_th=False),
    "classifier": _FamilyEntry("Classifier", "classify", True),
}

# Verified against MaixCDK: YOLO11/YOLOv8/YOLOv5 push (x, y) pairs (stride 2),
# while HandLandmarks prepends 8 palm values before (x, y, z) triplets (stride 3).
_KEYPOINT_LAYOUTS: dict[str, tuple[int, int]] = {
    "yolo11": (0, 2),
    "yolov8": (0, 2),
    "yolov5": (0, 2),
    "hand_landmarks": (8, 3),
}


def _import_maix_nn() -> Any:
    try:
        return importlib.import_module("maix.nn")
    except Exception as exc:
        raise ModelConfigError(
            f"maix.nn runtime is unavailable: {exc}",
            E_BACKEND_UNAVAILABLE,
        ) from exc


def _import_maix_image() -> Any:
    try:
        return importlib.import_module("maix.image")
    except Exception as exc:
        raise ModelConfigError(
            f"maix.image runtime is unavailable: {exc}",
            E_BACKEND_UNAVAILABLE,
        ) from exc


def _verify_readable(path: str) -> None:
    try:
        with open(path, "rb") as handle:
            handle.read(1)
    except OSError as exc:
        raise ModelLoadError(
            f"model file '{path}' cannot be read: {exc.strerror or exc}",
            E_MODEL_LOAD_FAILED,
        ) from exc


def parse_mud_metadata(mud_path: str) -> tuple[str, tuple[str, ...], str]:
    """Read ``(model_type, labels, sub_type)`` from a ``.mud`` ini file."""
    if not mud_path:
        return "", (), ""
    parser = configparser.ConfigParser(interpolation=None)
    try:
        if not parser.read(mud_path, encoding="utf-8"):
            return "", (), ""
    except Exception as exc:
        logger.debug("Could not parse MUD '%s': %s", mud_path, exc)
        return "", (), ""

    model_type = parser.get("extra", "model_type", fallback="").strip()
    sub_type = parser.get("extra", "type", fallback="").strip()
    raw_labels = parser.get("extra", "labels", fallback="").strip()
    labels: tuple[str, ...] = ()
    if raw_labels:
        label_file: Optional[Path] = None
        if "," not in raw_labels and "\n" not in raw_labels:
            for probe in (Path(raw_labels), Path(mud_path).parent / raw_labels):
                try:
                    if probe.is_file():
                        label_file = probe
                        break
                except OSError:
                    # Inline label strings longer than NAME_MAX (255 bytes) raise
                    # ENAMETOOLONG on stat() in Linux / Python 3.13.
                    continue
        if label_file is not None:
            labels = tuple(
                line.strip()
                for line in label_file.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        else:
            labels = tuple(item.strip() for item in raw_labels.split(",") if item.strip())
    return model_type, labels, sub_type


def _resolve_family(spec: ModelSpec, mud_family: str) -> str:
    explicit = spec.family if spec.family not in ("", "auto") else ""
    if explicit and mud_family and explicit != mud_family:
        raise ModelConfigError(
            f"model '{spec.name}' declares family '{explicit}' "
            f"but MUD declares '{mud_family}'",
            E_MODEL_TYPE_UNSUPPORTED,
        )
    family = explicit or mud_family
    if not family:
        raise ModelConfigError(
            f"cannot resolve model family for '{spec.name}' from '{spec.model}'",
            E_MODEL_TYPE_UNSUPPORTED,
        )
    if family not in _FAMILY_TABLE:
        raise ModelConfigError(
            f"unsupported maix_nn model family '{family}'",
            E_MODEL_TYPE_UNSUPPORTED,
        )
    return family


def _resolve_fit(maix_image: Any, fit_name: str) -> Any:
    fit_enum = getattr(maix_image, "Fit", None)
    if fit_enum is None:
        return None
    mapping = {
        "contain": "FIT_CONTAIN",
        "cover": "FIT_COVER",
        "fill": "FIT_FILL",
    }
    attr = mapping.get(fit_name.lower())
    if attr is None:
        raise ModelConfigError(
            f"unsupported maix_nn fit mode '{fit_name}'", E_MODEL_TYPE_UNSUPPORTED
        )
    return getattr(fit_enum, attr, None)


def _format_to_color(maix_image: Any, fmt: Any) -> ColorOrder:
    fmt_enum = getattr(maix_image, "Format", None)
    if fmt_enum is None or fmt is None:
        return "rgb"
    if fmt == getattr(fmt_enum, "FMT_BGR888", object()):
        return "bgr"
    if fmt == getattr(fmt_enum, "FMT_GRAYSCALE", object()):
        return "gray"
    return "rgb"


def _to_maix_image(
    packet: FramePacket,
    maix_image: Any,
    expected_fmt: Any,
) -> tuple[Any, Any]:
    """Convert ``packet`` to a ``maix.image.Image`` matching ``expected_fmt``.

    Returns ``(image, keepalive_ref)``.  ``keepalive_ref`` MUST stay alive until
    the C++ ``detect`` / ``classify`` call finishes because ``cv2image(...,
    copy=False)`` borrows the ndarray buffer without copying.
    """
    if packet.native is not None:
        fmt_fn = getattr(packet.native, "format", None)
        if not callable(fmt_fn) or expected_fmt is None or fmt_fn() == expected_fmt:
            return packet.native, packet.native
        to_fmt = getattr(packet.native, "to_format", None)
        if callable(to_fmt):
            converted = to_fmt(expected_fmt)
            return converted, converted

    target_color = _format_to_color(maix_image, expected_fmt)
    arr = packet.as_numpy(target_color, contiguous=True)
    img = maix_image.cv2image(arr, bgr=(target_color == "bgr"), copy=False)
    return img, arr


def _convert_keypoints(obj: Any, family: str) -> tuple[Keypoint, ...]:
    pts = getattr(obj, "points", None)
    if not pts:
        return ()
    layout = _KEYPOINT_LAYOUTS.get(family)
    if layout is None:
        raise ContractError(
            f"no keypoint layout declared for model family '{family}'",
            E_OUTPUT_LAYOUT_MISMATCH,
        )
    offset, stride = layout
    payload = len(pts) - offset
    if payload <= 0:
        return ()
    if payload % stride != 0:
        raise ContractError(
            f"keypoint payload length {len(pts)} does not fit family '{family}' "
            f"(offset={offset}, stride={stride})",
            E_OUTPUT_LAYOUT_MISMATCH,
        )
    out: list[Keypoint] = []
    for idx in range(offset, len(pts), stride):
        score = float(pts[idx + 2]) if stride == 3 else 0.0
        out.append(
            Keypoint(
                x=float(pts[idx]),
                y=float(pts[idx + 1]),
                score=score,
                id=(idx - offset) // stride,
            )
        )
    return tuple(out)


def _label_at(labels: tuple[str, ...], class_id: int) -> str:
    if 0 <= class_id < len(labels):
        return labels[class_id]
    return ""


class _MaixNnBase:
    """Shared lifecycle, metadata, warmup, and frame-adaptation logic."""

    def __init__(
        self,
        spec: ModelSpec,
        model: Any,
        family: str,
        labels: tuple[str, ...],
        maix_image: Any,
        fit: Any,
    ) -> None:
        self._spec = spec
        self._model = model
        self._maix_image = maix_image
        self._fit = fit
        self._expected_fmt = self._read_input_format(model, maix_image)
        input_size = self._read_input_size(model)
        effective_labels = self._read_labels(model, labels)
        self._meta = ModelMeta(
            name=spec.name,
            task=spec.task,
            family=family,
            backend=BACKEND_ID,
            input_size=input_size,
            labels=effective_labels,
            extra={"model_path": spec.model},
        )

    @property
    def meta(self) -> ModelMeta:
        return self._meta

    def _infer_warmup(self, img: Any) -> None:
        raise NotImplementedError

    def warmup(self) -> None:
        if self._model is None:
            return
        w, h = self._meta.input_size
        if w <= 0 or h <= 0:
            w, h = 64, 64
        color = _format_to_color(self._maix_image, self._expected_fmt)
        channels = 1 if color == "gray" else 3
        dummy = np.zeros((h, w, channels) if channels == 3 else (h, w), dtype=np.uint8)
        packet = FramePacket(data=dummy, color=color)
        img, keepalive = _to_maix_image(packet, self._maix_image, self._expected_fmt)
        _ = keepalive
        self._infer_warmup(img)

    def close(self) -> None:
        self._model = None

    def _prepare_image(self, frame: FramePacket | np.ndarray) -> tuple[Any, Any]:
        """Coerce ``frame`` and convert to a MaixPy Image matching ``_expected_fmt``."""
        packet = FramePacket.coerce(frame)
        w, h = packet.size
        if w <= 0 or h <= 0:
            raise AIError("frame has no measurable size", E_INVALID_INPUT)
        try:
            return _to_maix_image(packet, self._maix_image, self._expected_fmt)
        except AIError:
            raise
        except Exception as exc:
            raise AIError(f"frame conversion failed: {exc}", E_INVALID_INPUT) from exc

    @staticmethod
    def _read_input_format(model: Any, maix_image: Any) -> Any:
        try:
            return model.input_format()
        except Exception:
            return maix_image.Format.FMT_RGB888

    @staticmethod
    def _read_input_size(model: Any) -> tuple[int, int]:
        try:
            return (int(model.input_width()), int(model.input_height()))
        except Exception:
            return (0, 0)

    @staticmethod
    def _read_labels(model: Any, fallback: tuple[str, ...]) -> tuple[str, ...]:
        raw = model.labels
        return tuple(str(x) for x in raw) if raw else fallback


class MaixNnDetector(_MaixNnBase):
    """End-to-end object detector backed by ``maix.nn``."""

    def __init__(
        self,
        spec: ModelSpec,
        model: Any,
        family: str,
        labels: tuple[str, ...],
        maix_image: Any,
        fit: Any,
    ) -> None:
        if not callable(getattr(model, "detect", None)):
            raise ContractError(
                f"model class {type(model).__name__} provides no detect()",
                E_OUTPUT_LAYOUT_MISMATCH,
            )
        super().__init__(spec, model, family, labels, maix_image, fit)
        self._default_conf = float(spec.params.get("conf_th", 0.3))
        self._default_iou = float(spec.params.get("iou_th", 0.4))

    def _infer_warmup(self, img: Any) -> None:
        self._model.detect(img)

    def detect(
        self,
        frame: FramePacket | np.ndarray,
        *,
        conf_th: float = 0.3,
        iou_th: float = 0.4,
    ) -> InferResult[tuple[Detection, ...]]:
        started = time.perf_counter()
        if self._model is None:
            return InferResult.failure(
                (),
                model=self._meta.name,
                error_code=E_MODEL_NOT_LOADED,
                error_message="model is closed",
            )

        try:
            img, keepalive = self._prepare_image(frame)
        except AIError as exc:
            return InferResult.failure(
                (),
                model=self._meta.name,
                error_code=exc.code,
                error_message=str(exc),
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        eff_conf = float(conf_th if conf_th is not None else self._default_conf)
        eff_iou = float(iou_th if iou_th is not None else self._default_iou)

        try:
            kwargs: dict[str, Any] = {"conf_th": eff_conf, "iou_th": eff_iou}
            if self._fit is not None:
                kwargs["fit"] = self._fit
            objects = self._model.detect(img, **kwargs)
            _ = keepalive
        except Exception as exc:
            return InferResult.failure(
                (),
                model=self._meta.name,
                error_code=E_INFER_FAILED,
                error_message=f"maix.nn detect() failed: {exc}",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        detections: list[Detection] = []
        labels = self._meta.labels
        for obj in objects or ():
            score = float(obj.score)
            if score < eff_conf:
                continue
            raw_angle = getattr(obj, "angle", None)
            angle = (
                float(raw_angle)
                if raw_angle is not None and raw_angle != -9999
                else None
            )
            class_id = int(obj.class_id)
            detections.append(
                Detection(
                    x=int(obj.x),
                    y=int(obj.y),
                    w=int(obj.w),
                    h=int(obj.h),
                    class_id=class_id,
                    score=score,
                    label=_label_at(labels, class_id),
                    angle=angle,
                    keypoints=_convert_keypoints(obj, self._meta.family),
                )
            )
        latency_ms = (time.perf_counter() - started) * 1000.0
        return InferResult.success(tuple(detections), model=self._meta.name, latency_ms=latency_ms)


class MaixNnClassifier(_MaixNnBase):
    """End-to-end image classifier backed by ``maix.nn.Classifier``."""

    def __init__(
        self,
        spec: ModelSpec,
        model: Any,
        family: str,
        labels: tuple[str, ...],
        maix_image: Any,
        fit: Any,
    ) -> None:
        if not callable(getattr(model, "classify", None)):
            raise ContractError(
                f"model class {type(model).__name__} provides no classify()",
                E_OUTPUT_LAYOUT_MISMATCH,
            )
        super().__init__(spec, model, family, labels, maix_image, fit)

    def _infer_warmup(self, img: Any) -> None:
        self._model.classify(img)

    def classify(
        self,
        frame: FramePacket | np.ndarray,
        *,
        top_k: int = 5,
    ) -> InferResult[tuple[ClassScore, ...]]:
        started = time.perf_counter()
        if self._model is None:
            return InferResult.failure(
                (),
                model=self._meta.name,
                error_code=E_MODEL_NOT_LOADED,
                error_message="model is closed",
            )

        try:
            img, keepalive = self._prepare_image(frame)
        except AIError as exc:
            return InferResult.failure(
                (),
                model=self._meta.name,
                error_code=exc.code,
                error_message=str(exc),
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        try:
            kwargs: dict[str, Any] = {}
            if self._fit is not None:
                kwargs["fit"] = self._fit
            raw = self._model.classify(img, **kwargs)
            _ = keepalive
        except Exception as exc:
            return InferResult.failure(
                (),
                model=self._meta.name,
                error_code=E_INFER_FAILED,
                error_message=f"maix.nn classify() failed: {exc}",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )

        labels = self._meta.labels
        scores = [
            ClassScore(
                class_id=int(cid),
                score=float(prob),
                label=_label_at(labels, int(cid)),
            )
            for cid, prob in (raw or ())
        ]
        scores.sort(key=lambda item: item.score, reverse=True)
        if top_k > 0:
            scores = scores[:top_k]
        latency_ms = (time.perf_counter() - started) * 1000.0
        return InferResult.success(tuple(scores), model=self._meta.name, latency_ms=latency_ms)


def build_maix_nn_task(spec: ModelSpec) -> TaskInterface:
    """Build a ``DetectorTask`` or ``ClassifierTask`` from a ``ModelSpec``."""
    _verify_readable(spec.model)
    mud_family, mud_labels, _ = parse_mud_metadata(spec.manifest or spec.model)
    family = _resolve_family(spec, mud_family)
    entry = _FAMILY_TABLE[family]

    if spec.task and spec.task != entry.task:
        raise TaskUnsupportedError(
            f"model '{spec.name}' has family '{family}' (task='{entry.task}'), "
            f"which cannot satisfy requested task '{spec.task}'",
            E_TASK_UNSUPPORTED,
        )

    maix_nn = _import_maix_nn()
    maix_image = _import_maix_image()
    slot_cls = getattr(maix_nn, entry.cls_name, None)
    if slot_cls is None:
        raise ModelConfigError(
            f"firmware maix.nn provides no '{entry.cls_name}' class for family '{family}'",
            E_MODEL_TYPE_UNSUPPORTED,
        )

    fit_name = str(spec.runtime.get("fit", "contain"))
    fit = _resolve_fit(maix_image, fit_name)

    try:
        if entry.accepts_dual_buff:
            dual_buff = bool(spec.runtime.get("dual_buff", False))
            model = slot_cls(spec.model, dual_buff=dual_buff)
        else:
            model = slot_cls(spec.model)
    except AIError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            f"failed to load maix_nn model '{spec.name}' from '{spec.model}': {exc}",
            E_MODEL_LOAD_FAILED,
        ) from exc

    if entry.task == "classify":
        return MaixNnClassifier(spec, model, family, mud_labels, maix_image, fit)
    return MaixNnDetector(spec, model, family, mud_labels, maix_image, fit)
