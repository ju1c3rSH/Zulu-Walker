"""ModelManager: lifecycle, preload, quiescence-safe switching, and task binding."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Iterator, Optional, TypeVar

import numpy as np

from framework.ai.config import DEFAULT_SWITCH_TIMEOUT_MS, ModelSpec
from framework.ai.tasks import ClassifierTask, DetectorTask, TaskInterface
from framework.ai.types import (
    AIError,
    ClassScore,
    Detection,
    E_INFER_FAILED,
    E_MODEL_CONFLICT,
    E_MODEL_NOT_LOADED,
    E_SWITCH_TIMEOUT,
    E_TASK_UNSUPPORTED,
    FramePacket,
    HARD_ERROR_CODES,
    InferResult,
    ManagerHealth,
    ModelConfigError,
    ModelMeta,
    ModelStats,
    SwitchTimeoutError,
    TaskUnsupportedError,
)

logger = logging.getLogger(__name__)

TTask = TypeVar("TTask", bound=TaskInterface)
BackendBuilder = Callable[[ModelSpec], TaskInterface]

__all__ = [
    "BackendBuilder",
    "ManagedClassifier",
    "ManagedDetector",
    "ModelManager",
    "SlotState",
]


class SlotState(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    READY = "ready"
    UNLOADING = "unloading"
    FAILED = "failed"


@dataclass
class _MutableStats:
    name: str
    backend: str
    infer_count: int = 0
    infer_avg_ms: float = 0.0
    infer_fps: float = 0.0
    error_count: int = 0
    last_error_code: str = ""
    load_ms: float = 0.0
    started_at: float = field(default_factory=time.monotonic)

    def record_ok(self, latency_ms: float) -> None:
        self.infer_count += 1
        self.infer_avg_ms += (latency_ms - self.infer_avg_ms) / self.infer_count
        elapsed = time.monotonic() - self.started_at
        self.infer_fps = self.infer_count / elapsed if elapsed > 0.0 else 0.0

    def record_error(self, code: str) -> None:
        self.error_count += 1
        self.last_error_code = code

    def snapshot(self) -> ModelStats:
        return ModelStats(
            name=self.name,
            backend=self.backend,
            infer_count=self.infer_count,
            infer_avg_ms=self.infer_avg_ms,
            infer_fps=self.infer_fps,
            error_count=self.error_count,
            last_error_code=self.last_error_code,
            load_ms=self.load_ms,
        )


@dataclass
class _ModelSlot:
    spec: ModelSpec
    stats: _MutableStats
    state: SlotState = SlotState.UNLOADED
    task: Optional[TaskInterface] = None
    active_borrows: int = 0


def _default_builder(spec: ModelSpec) -> TaskInterface:
    from framework.ai.backends import build_task

    return build_task(spec)


class ModelManager:
    """Lifecycle, hot-swap, concurrency safety, and observability for AI tasks."""

    def __init__(
        self,
        *,
        switch_timeout_ms: int = DEFAULT_SWITCH_TIMEOUT_MS,
        builder: Optional[BackendBuilder] = None,
        default_backend: str = "",
    ) -> None:
        if switch_timeout_ms <= 0:
            raise ValueError("switch_timeout_ms must be positive")
        self._switch_timeout_ms = int(switch_timeout_ms)
        self._builder: BackendBuilder = builder or _default_builder
        self._default_backend = default_backend

        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._load_lock = threading.Lock()

        self._slots: dict[str, _ModelSlot] = {}
        self._active_name: str = ""
        self._inflight: int = 0

        self._error_count: int = 0
        self._last_error_code: str = ""
        self._degraded: bool = False

    # ------------------------------------------------------------------ #
    # Registration
    # ------------------------------------------------------------------ #

    def register(self, spec: ModelSpec) -> None:
        """Register a model spec without loading its weights."""
        effective_backend = spec.backend or self._default_backend
        if effective_backend != spec.backend:
            spec = ModelSpec(
                name=spec.name,
                model=spec.model,
                task=spec.task,
                manifest=spec.manifest,
                family=spec.family,
                backend=effective_backend,
                preload=spec.preload,
                warmup=spec.warmup,
                params=dict(spec.params),
                runtime=dict(spec.runtime),
                model_type=spec.model_type,
            )

        with self._lock:
            existing = self._slots.get(spec.name)
            if existing is not None and existing.state in (
                SlotState.LOADING,
                SlotState.READY,
                SlotState.UNLOADING,
            ):
                raise ModelConfigError(
                    f"model '{spec.name}' is currently {existing.state.value}; "
                    "unload it before re-registering",
                    E_MODEL_CONFLICT,
                )
            self._slots[spec.name] = _ModelSlot(
                spec=spec,
                stats=_MutableStats(name=spec.name, backend=spec.backend),
            )
        logger.info(
            "Registered model '%s' -> %s (backend=%s, task=%s)",
            spec.name,
            spec.model,
            spec.backend,
            spec.task,
        )

    def unregister(self, name: str) -> None:
        """Unload if needed and remove a registered model."""
        with self._lock:
            slot = self._slots.get(name)
            if slot is None:
                logger.warning("Attempt to unregister unknown model '%s'", name)
                return
        self.unload(name)
        with self._lock:
            self._slots.pop(name, None)

    # ------------------------------------------------------------------ #
    # Lifecycle & Switching
    # ------------------------------------------------------------------ #

    def preload(self, budget_ms: Optional[int] = None) -> None:
        """Load all models marked ``preload=True`` serially in startup order."""
        with self._lock:
            candidates = [
                slot.spec.name
                for slot in self._slots.values()
                if slot.spec.preload and slot.state != SlotState.READY
            ]

        started = time.perf_counter()
        for name in candidates:
            if budget_ms is not None:
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                if elapsed_ms >= budget_ms:
                    logger.warning(
                        "Preload budget exhausted (%.1fms >= %dms); skipping remaining %s",
                        elapsed_ms,
                        budget_ms,
                        candidates[candidates.index(name) :],
                    )
                    break
            with self._load_lock:
                self._load_slot(name)

    def switch(self, name: str) -> None:
        """Activate ``name``, loading it first if not yet ready."""
        with self._lock:
            slot = self._slots.get(name)
            if slot is None:
                raise ModelConfigError(
                    f"Cannot switch to unknown model '{name}'", E_MODEL_NOT_LOADED
                )
            if slot.state == SlotState.READY:
                # Hot pointer swap for an already-loaded model.
                self._active_name = name
                self._clear_error_locked()
                logger.info("Switched active model -> '%s' (hot swap)", name)
                return

        with self._load_lock:
            with self._lock:
                slot = self._slots.get(name)
                if slot is None:
                    raise ModelConfigError(
                        f"Cannot switch to unknown model '{name}'", E_MODEL_NOT_LOADED
                    )
                if slot.state == SlotState.READY:
                    self._active_name = name
                    self._clear_error_locked()
                    return
                self._await_quiescence_locked()

            self._load_slot(name)
            with self._lock:
                self._active_name = name
                self._clear_error_locked()
        logger.info("Switched active model -> '%s'", name)

    def unload(self, name: Optional[str] = None) -> None:
        """Release the task resources of ``name`` (or the active model)."""
        with self._load_lock:
            with self._lock:
                target = name if name is not None else self._active_name
                if not target:
                    return
                slot = self._slots.get(target)
                if slot is None or slot.task is None:
                    if target == self._active_name:
                        self._active_name = ""
                    return
                self._await_slot_quiescence_locked(slot)
                task = slot.task
                slot.state = SlotState.UNLOADING
                slot.task = None
                if target == self._active_name:
                    self._active_name = ""

            self._close_task(target, task)
            with self._lock:
                if target in self._slots:
                    self._slots[target].state = SlotState.UNLOADED

    def close(self) -> None:
        """Unload all loaded models and clear the active pointer."""
        with self._lock:
            names = list(self._slots.keys())
        for name in names:
            try:
                self.unload(name)
            except Exception as exc:
                logger.warning("Failed to unload model '%s' during close: %s", name, exc)

    # ------------------------------------------------------------------ #
    # Task Borrowing & Proxies
    # ------------------------------------------------------------------ #

    @contextmanager
    def use(self, task_type: type[TTask]) -> Iterator[TTask]:
        """Borrow the active model as ``task_type`` across an inference call."""
        with self._lock:
            if not self._active_name:
                self._record_failure_locked(None, E_MODEL_NOT_LOADED)
                raise AIError("no active model is loaded", E_MODEL_NOT_LOADED)
            slot = self._slots.get(self._active_name)
            if slot is None or slot.state != SlotState.READY or slot.task is None:
                self._record_failure_locked(slot, E_MODEL_NOT_LOADED)
                raise AIError(
                    f"active model '{self._active_name}' is not ready",
                    E_MODEL_NOT_LOADED,
                )
            if not isinstance(slot.task, task_type):
                err = TaskUnsupportedError(
                    f"active model '{slot.spec.name}' ({type(slot.task).__name__}) "
                    f"does not satisfy {task_type.__name__}",
                    E_TASK_UNSUPPORTED,
                )
                self._record_failure_locked(slot, err.code)
                raise err
            task = slot.task
            slot.active_borrows += 1
            self._inflight += 1

        try:
            yield task
        except AIError as exc:
            with self._lock:
                self._record_failure_locked(slot, exc.code)
            raise
        except Exception as exc:
            with self._lock:
                self._record_failure_locked(slot, E_INFER_FAILED)
            raise AIError(str(exc), E_INFER_FAILED) from exc
        finally:
            with self._condition:
                slot.active_borrows -= 1
                self._inflight -= 1
                self._condition.notify_all()

    def bind_detector(self) -> "ManagedDetector":
        """Return a stable DetectorTask proxy bound to this manager."""
        return ManagedDetector(self)

    def bind_classifier(self) -> "ManagedClassifier":
        """Return a stable ClassifierTask proxy bound to this manager."""
        return ManagedClassifier(self)

    def record_result(self, result: InferResult[Any]) -> None:
        """Record an InferResult returned from a direct ``use()`` block."""
        with self._lock:
            slot = self._slots.get(result.model) or self._slots.get(self._active_name)
            if result.ok:
                if slot is not None:
                    slot.stats.record_ok(result.latency_ms)
                self._clear_error_locked()
            else:
                code = result.error_code or E_INFER_FAILED
                self._record_failure_locked(slot, code)

    # ------------------------------------------------------------------ #
    # Introspection & Observability
    # ------------------------------------------------------------------ #

    @property
    def models(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._slots.keys())

    @property
    def loaded_models(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(
                name for name, slot in self._slots.items() if slot.state == SlotState.READY
            )

    @property
    def active_model(self) -> str:
        with self._lock:
            return self._active_name

    @property
    def active_meta(self) -> Optional[ModelMeta]:
        with self._lock:
            slot = self._slots.get(self._active_name)
            if slot is None or slot.task is None:
                return None
            return slot.task.meta

    def active_meta_for(self, task_type: type[TTask]) -> ModelMeta:
        """Return active model metadata after checking ``task_type``."""
        with self._lock:
            if not self._active_name:
                raise AIError("no active model is loaded", E_MODEL_NOT_LOADED)
            slot = self._slots.get(self._active_name)
            if slot is None or slot.task is None:
                raise AIError("active model is not loaded", E_MODEL_NOT_LOADED)
            if not isinstance(slot.task, task_type):
                raise TaskUnsupportedError(
                    f"active model '{slot.spec.name}' does not satisfy {task_type.__name__}",
                    E_TASK_UNSUPPORTED,
                )
            return slot.task.meta

    def stats(self, name: Optional[str] = None) -> dict[str, ModelStats]:
        with self._lock:
            if name is not None:
                slot = self._slots.get(name)
                return {name: slot.stats.snapshot()} if slot is not None else {}
            return {k: slot.stats.snapshot() for k, slot in self._slots.items()}

    def health(self) -> ManagerHealth:
        with self._lock:
            loaded = tuple(
                k for k, s in self._slots.items() if s.state == SlotState.READY
            )
            if not self._active_name:
                state = "empty"
            elif self._degraded:
                state = "degraded"
            else:
                state = "ready"
            return ManagerHealth(
                active_model=self._active_name,
                state=state,
                degraded=self._degraded,
                error_count=self._error_count,
                last_error_code=self._last_error_code,
                loaded_models=loaded,
            )

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _load_slot(self, name: str) -> None:
        with self._lock:
            slot = self._slots.get(name)
            if slot is None:
                raise ModelConfigError(f"unknown model '{name}'", E_MODEL_NOT_LOADED)
            if slot.state == SlotState.READY and slot.task is not None:
                return
            slot.state = SlotState.LOADING
            spec = slot.spec

        started = time.perf_counter()
        task: Optional[TaskInterface] = None
        try:
            task = self._builder(spec)
            if spec.warmup:
                task.warmup()
        except Exception:
            if task is not None:
                self._close_task(name, task)
            with self._lock:
                if name in self._slots:
                    self._slots[name].state = SlotState.FAILED
                    self._slots[name].task = None
            raise

        load_ms = (time.perf_counter() - started) * 1000.0
        with self._lock:
            slot = self._slots[name]
            slot.task = task
            slot.state = SlotState.READY
            slot.stats.load_ms = load_ms
        logger.info("Loaded model '%s' in %.1f ms", name, load_ms)

    def _await_quiescence_locked(self) -> None:
        deadline = time.monotonic() + self._switch_timeout_ms / 1000.0
        while self._inflight > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise SwitchTimeoutError(
                    f"switch timed out after {self._switch_timeout_ms} ms with "
                    f"{self._inflight} in-flight inferences",
                    E_SWITCH_TIMEOUT,
                )
            self._condition.wait(remaining)

    def _await_slot_quiescence_locked(self, slot: _ModelSlot) -> None:
        deadline = time.monotonic() + self._switch_timeout_ms / 1000.0
        while slot.active_borrows > 0:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise SwitchTimeoutError(
                    f"unload of '{slot.spec.name}' timed out after {self._switch_timeout_ms} ms "
                    f"with {slot.active_borrows} active borrows",
                    E_SWITCH_TIMEOUT,
                )
            self._condition.wait(remaining)

    def _record_failure_locked(self, slot: Optional[_ModelSlot], code: str) -> None:
        if slot is not None:
            slot.stats.record_error(code)
        self._error_count += 1
        self._last_error_code = code
        self._degraded = True

    def _clear_error_locked(self) -> None:
        self._error_count = 0
        self._last_error_code = ""
        self._degraded = False

    @staticmethod
    def _close_task(name: str, task: TaskInterface) -> None:
        try:
            task.close()
        except Exception as exc:
            logger.warning("Closing task '%s' failed: %s", name, exc)


class _ManagedTaskProxy:
    """Shared safe-execution wrapper for task proxies bound to a ModelManager."""

    def __init__(self, manager: ModelManager) -> None:
        self._manager = manager

    def warmup(self) -> None:
        with self._manager.use(TaskInterface) as task:
            task.warmup()

    def close(self) -> None:
        self._manager.unload()

    def _execute(
        self,
        task_type: type[TTask],
        empty: Any,
        fn: Callable[[TTask], InferResult[Any]],
    ) -> InferResult[Any]:
        started = time.perf_counter()
        try:
            with self._manager.use(task_type) as task:
                result = fn(task)
        except AIError as exc:
            if exc.code in HARD_ERROR_CODES:
                raise
            return InferResult.failure(
                empty,
                model=self._manager.active_model,
                error_code=exc.code,
                error_message=str(exc),
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        self._manager.record_result(result)
        return result


class ManagedDetector(_ManagedTaskProxy):
    """Stable ``DetectorTask`` proxy that tracks the active model on a manager."""

    @property
    def meta(self) -> ModelMeta:
        return self._manager.active_meta_for(DetectorTask)

    def detect(
        self,
        frame: FramePacket | np.ndarray,
        *,
        conf_th: float = 0.3,
        iou_th: float = 0.4,
    ) -> InferResult[tuple[Detection, ...]]:
        return self._execute(
            DetectorTask,
            (),
            lambda det: det.detect(frame, conf_th=conf_th, iou_th=iou_th),
        )


class ManagedClassifier(_ManagedTaskProxy):
    """Stable ``ClassifierTask`` proxy that tracks the active model on a manager."""

    @property
    def meta(self) -> ModelMeta:
        return self._manager.active_meta_for(ClassifierTask)

    def classify(
        self,
        frame: FramePacket | np.ndarray,
        *,
        top_k: int = 5,
    ) -> InferResult[tuple[ClassScore, ...]]:
        return self._execute(
            ClassifierTask,
            (),
            lambda clf: clf.classify(frame, top_k=top_k),
        )
