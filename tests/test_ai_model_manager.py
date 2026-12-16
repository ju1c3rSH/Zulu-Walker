"""Unit tests for ModelManager, TaskInterface proxies, config, and state machines."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from framework.ai import (
    AIError,
    ClassScore,
    ClassifierTask,
    Detection,
    DetectorTask,
    E_BACKEND_UNAVAILABLE,
    E_INFER_FAILED,
    E_MODEL_CONFLICT,
    E_MODEL_NOT_LOADED,
    E_MODEL_TYPE_UNSUPPORTED,
    E_SWITCH_TIMEOUT,
    E_TASK_UNSUPPORTED,
    FramePacket,
    InferResult,
    ModelConfigError,
    ModelLoadError,
    ModelManager,
    ModelMeta,
    ModelSpec,
    SlotState,
    SwitchTimeoutError,
    TaskUnsupportedError,
    parse_ai_config,
)


class _FakeDetector:
    def __init__(self, spec: ModelSpec, *, fail_runtime: bool = False, delay_s: float = 0.0) -> None:
        self.spec = spec
        self.fail_runtime = fail_runtime
        self.delay_s = delay_s
        self.closed = False
        self.warmed = False
        self._meta = ModelMeta(
            name=spec.name,
            task="detect",
            family="yolo11",
            backend=spec.backend or "mock",
            input_size=(64, 64),
            labels=("ball",),
        )

    @property
    def meta(self) -> ModelMeta:
        return self._meta

    def warmup(self) -> None:
        self.warmed = True

    def close(self) -> None:
        self.closed = True

    def detect(
        self,
        frame: FramePacket | np.ndarray,
        *,
        conf_th: float = 0.3,
        iou_th: float = 0.4,
    ) -> InferResult[tuple[Detection, ...]]:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        if self.fail_runtime:
            raise RuntimeError("npu error")
        det = Detection(x=1, y=2, w=10, h=10, class_id=0, score=0.9, label="ball")
        return InferResult.success((det,), model=self._meta.name, latency_ms=1.5)


class _FakeClassifier:
    def __init__(self, spec: ModelSpec) -> None:
        self.closed = False
        self._meta = ModelMeta(
            name=spec.name,
            task="classify",
            family="classifier",
            backend=spec.backend or "mock",
            input_size=(32, 32),
            labels=("cat", "dog"),
        )

    @property
    def meta(self) -> ModelMeta:
        return self._meta

    def warmup(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def classify(
        self, frame: FramePacket | np.ndarray, *, top_k: int = 5
    ) -> InferResult[tuple[ClassScore, ...]]:
        return InferResult.success(
            (ClassScore(class_id=0, score=0.95, label="cat"),),
            model=self._meta.name,
            latency_ms=0.8,
        )


def _dummy_frame() -> FramePacket:
    return FramePacket(data=np.zeros((32, 32, 3), dtype=np.uint8), color="bgr")


def test_parse_ai_config_supports_v2_and_legacy_fields():
    cfg = parse_ai_config(
        {
            "backend": "maix_nn",
            "switch_timeout_ms": 1500,
            "preload_budget_ms": 2000,
            "models": [
                {
                    "name": "m1",
                    "model": "m1.mud",
                    "preload": True,
                    "warmup": True,
                    "params": {"conf_th": 0.4},
                }
            ],
            "active": "m1",
        }
    )
    assert cfg.backend == "maix_nn"
    assert cfg.switch_timeout_ms == 1500
    assert cfg.preload_budget_ms == 2000
    assert cfg.models[0].name == "m1"
    assert cfg.models[0].preload is True
    assert cfg.active == "m1"


def test_parse_ai_config_rejects_duplicate_names_and_unknown_active():
    with pytest.raises(ModelConfigError) as exc1:
        parse_ai_config(
            {
                "backend": "maix_nn",
                "models": [
                    {"name": "a", "model": "a.mud"},
                    {"name": "a", "model": "b.mud"},
                ],
            }
        )
    assert exc1.value.code == E_MODEL_CONFLICT

    with pytest.raises(ModelConfigError) as exc2:
        parse_ai_config(
            {
                "backend": "maix_nn",
                "models": [{"name": "a", "model": "a.mud"}],
                "active": "missing",
            }
        )
    assert exc2.value.code == E_MODEL_TYPE_UNSUPPORTED

    with pytest.raises(ModelConfigError) as exc3:
        parse_ai_config({"models": []})
    assert exc3.value.code == E_BACKEND_UNAVAILABLE


def test_preload_honors_budget_and_propagates_load_failures():
    loaded: list[str] = []

    def slow_builder(spec: ModelSpec):
        time.sleep(0.03)
        loaded.append(spec.name)
        return _FakeDetector(spec)

    mgr = ModelManager(builder=slow_builder)
    mgr.register(ModelSpec(name="a", model="a.mud", preload=True, warmup=True))
    mgr.register(ModelSpec(name="b", model="b.mud", preload=True))
    mgr.preload(budget_ms=10)

    assert loaded == ["a"]
    assert mgr.loaded_models == ("a",)

    def failing_builder(spec: ModelSpec):
        raise ModelLoadError("bad file")

    mgr2 = ModelManager(builder=failing_builder)
    mgr2.register(ModelSpec(name="bad", model="bad.mud", preload=True))
    with pytest.raises(ModelLoadError):
        mgr2.preload()


def test_switch_hot_swaps_preloaded_model_without_closing_previous():
    instances: dict[str, _FakeDetector] = {}

    def builder(spec: ModelSpec):
        inst = _FakeDetector(spec)
        instances[spec.name] = inst
        return inst

    mgr = ModelManager(builder=builder)
    mgr.register(ModelSpec(name="m1", model="m1.mud", preload=True))
    mgr.register(ModelSpec(name="m2", model="m2.mud", preload=True))
    mgr.preload()

    mgr.switch("m1")
    with mgr.use(DetectorTask) as det:
        assert det.meta.name == "m1"
        # Hot swap to preloaded m2 does not block or close m1 while borrowed.
        mgr.switch("m2")
        assert mgr.active_model == "m2"
        assert not instances["m1"].closed

    mgr.close()
    assert instances["m1"].closed and instances["m2"].closed


def test_switch_to_unloaded_model_waits_and_times_out_cleanly():
    def builder(spec: ModelSpec):
        return _FakeDetector(spec, delay_s=0.15 if spec.name == "m1" else 0.0)

    mgr = ModelManager(switch_timeout_ms=40, builder=builder)
    mgr.register(ModelSpec(name="m1", model="m1.mud"))
    mgr.register(ModelSpec(name="m2", model="m2.mud"))
    mgr.switch("m1")

    entered = threading.Event()
    release = threading.Event()

    def worker():
        with mgr.use(DetectorTask):
            entered.set()
            release.wait(timeout=1.0)

    t = threading.Thread(target=worker)
    t.start()
    assert entered.wait(timeout=1.0)

    try:
        with pytest.raises(SwitchTimeoutError) as exc:
            mgr.switch("m2")
        assert exc.value.code == E_SWITCH_TIMEOUT
        # Active pointer must remain intact on timeout.
        assert mgr.active_model == "m1"
    finally:
        release.set()
        t.join(timeout=1.0)

    mgr.switch("m2")
    assert mgr.active_model == "m2"


def test_task_type_mismatch_raises_hard_task_unsupported():
    mgr = ModelManager(builder=lambda spec: _FakeClassifier(spec))
    mgr.register(ModelSpec(name="cls", model="cls.mud", task="classify"))
    mgr.switch("cls")

    with pytest.raises(TaskUnsupportedError) as exc:
        with mgr.use(DetectorTask):
            pass
    assert exc.value.code == E_TASK_UNSUPPORTED

    bound_det = mgr.bind_detector()
    with pytest.raises(TaskUnsupportedError):
        bound_det.detect(_dummy_frame())


def test_managed_detector_records_health_and_recovers():
    fail_flag = {"fail": True}

    def builder(spec: ModelSpec):
        return _FakeDetector(spec, fail_runtime=fail_flag["fail"])

    mgr = ModelManager(builder=builder)
    det = mgr.bind_detector()

    # No model loaded -> failure envelope + degraded health
    res0 = det.detect(_dummy_frame())
    assert not res0.ok
    assert res0.error_code == E_MODEL_NOT_LOADED
    assert mgr.health().degraded is True

    mgr.register(ModelSpec(name="m1", model="m1.mud"))
    mgr.switch("m1")
    assert mgr.health().state == "ready"

    # Runtime exception -> InferResult.failure + degraded
    res1 = det.detect(_dummy_frame())
    assert not res1.ok
    assert res1.error_code == E_INFER_FAILED
    assert mgr.health().state == "degraded"
    assert mgr.health().error_count == 1

    # Switch to healthy model -> clears degraded on success
    fail_flag["fail"] = False
    mgr.register(ModelSpec(name="m2", model="m2.mud"))
    mgr.switch("m2")
    res2 = det.detect(_dummy_frame())
    assert res2.ok
    assert len(res2.data) == 1
    assert res2.data[0].label == "ball"
    assert mgr.health().state == "ready"
    assert mgr.health().error_count == 0
    assert mgr.stats("m2")["m2"].infer_count == 1


def test_reregistering_loaded_model_raises_conflict():
    mgr = ModelManager(builder=lambda spec: _FakeDetector(spec))
    spec = ModelSpec(name="m1", model="m1.mud")
    mgr.register(spec)
    mgr.switch("m1")

    with pytest.raises(ModelConfigError) as exc:
        mgr.register(spec)
    assert exc.value.code == E_MODEL_CONFLICT

    mgr.unload("m1")
    mgr.register(spec)
    assert mgr._slots["m1"].state == SlotState.UNLOADED
