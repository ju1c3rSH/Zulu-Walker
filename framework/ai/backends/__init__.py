"""Backend registry mapping backend IDs to TaskInterface builders."""

from __future__ import annotations

from typing import Callable

from framework.ai.config import ModelSpec
from framework.ai.tasks import TaskInterface
from framework.ai.types import E_BACKEND_UNAVAILABLE, ModelConfigError

BackendBuilder = Callable[[ModelSpec], TaskInterface]

__all__ = [
    "BACKEND_REGISTRY",
    "build_task",
    "probe_backend",
]


def _probe_maix_nn() -> None:
    from framework.ai.backends.maix_nn import _import_maix_image, _import_maix_nn

    _import_maix_nn()
    _import_maix_image()


def _probe_tensor(backend_id: str) -> None:
    from framework.inference.registry import resolve_engine

    try:
        resolve_engine(backend_id)
    except ModelConfigError as exc:
        raise ModelConfigError(str(exc), E_BACKEND_UNAVAILABLE) from exc


def probe_backend(backend_id: str) -> None:
    """Verify at startup that ``backend_id`` is registered and usable."""
    if backend_id not in BACKEND_REGISTRY:
        raise ModelConfigError(
            f"backend '{backend_id}' is not registered; "
            f"known backends: {sorted(BACKEND_REGISTRY)}",
            E_BACKEND_UNAVAILABLE,
        )
    if backend_id == "maix_nn":
        _probe_maix_nn()
    else:
        _probe_tensor(backend_id)


def _build_maix_nn(spec: ModelSpec) -> TaskInterface:
    from framework.ai.backends.maix_nn import build_maix_nn_task

    return build_maix_nn_task(spec)


def _build_tensor(spec: ModelSpec) -> TaskInterface:
    from framework.ai.backends.tensor import build_tensor_task

    return build_tensor_task(spec)


BACKEND_REGISTRY: dict[str, BackendBuilder] = {
    "maix_nn": _build_maix_nn,
    "onnxruntime": _build_tensor,
    "ncnn": _build_tensor,
    "rknn_lite": _build_tensor,
}


def build_task(spec: ModelSpec) -> TaskInterface:
    """Resolve ``spec.backend`` and construct its ``TaskInterface``."""
    builder = BACKEND_REGISTRY.get(spec.backend)
    if builder is None:
        raise ModelConfigError(
            f"backend '{spec.backend}' is not registered; "
            f"known backends: {sorted(BACKEND_REGISTRY)}",
            E_BACKEND_UNAVAILABLE,
        )
    return builder(spec)
