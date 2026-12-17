"""Tests for MaixPy backend compatibility, tensor backend, Machine, and processor."""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))

from framework.ai import (
    ClassifierTask,
    ContractError,
    DetectorTask,
    E_BACKEND_UNAVAILABLE,
    E_MODEL_LOAD_FAILED,
    E_MODEL_TYPE_UNSUPPORTED,
    E_OUTPUT_LAYOUT_MISMATCH,
    FramePacket,
    ModelConfigError,
    ModelLoadError,
    ModelManager,
    ModelSpec,
)
from helpers_inference import onnx_artifact, tiny_pair, write_manifest


def _install_fake_maix(monkeypatch, *, expected_fmt="FMT_RGB888"):
    maix = types.ModuleType("maix")
    nn = types.ModuleType("maix.nn")
    image = types.ModuleType("maix.image")

    class Format:
        FMT_RGB888 = 0
        FMT_BGR888 = 1
        FMT_GRAYSCALE = 12

    class Fit:
        FIT_CONTAIN = 0
        FIT_COVER = 1
        FIT_FILL = 2

    fmt_val = getattr(Format, expected_fmt)
    calls = {"cv2image": [], "to_format": [], "init": [], "detect": [], "classify": []}

    class FakeImage:
        def __init__(self, w, h, fmt, data=None):
            self._w = w
            self._h = h
            self._fmt = fmt
            self._data = data

        def format(self):
            return self._fmt

        def width(self):
            return self._w

        def height(self):
            return self._h

        def to_format(self, target_fmt):
            calls["to_format"].append(target_fmt)
            return FakeImage(self._w, self._h, target_fmt, self._data)

    def cv2image(arr, bgr=True, copy=True):
        fmt = Format.FMT_BGR888 if bgr else Format.FMT_RGB888
        if arr.ndim == 2:
            fmt = Format.FMT_GRAYSCALE
        calls["cv2image"].append((arr.shape, arr.flags["C_CONTIGUOUS"], bgr, copy))
        return FakeImage(arr.shape[1], arr.shape[0], fmt, arr)

    image.Format = Format
    image.Fit = Fit
    image.Image = FakeImage
    image.cv2image = cv2image

    class _BaseDet:
        def __init__(self, path, dual_buff=True):
            calls["init"].append((type(self).__name__, path, dual_buff))
            self.labels = ["steelball"]

        def input_format(self):
            return fmt_val

        def input_width(self):
            return 64

        def input_height(self):
            return 64

    class YOLO11(_BaseDet):
        def detect(self, img, conf_th=0.5, iou_th=0.45, fit=None):
            calls["detect"].append(("YOLO11", img.format(), conf_th, iou_th, fit))
            return [
                SimpleNamespace(x=10, y=12, w=20, h=20, class_id=0, score=0.85, points=[1, 2, 3, 4], angle=-9999),
                SimpleNamespace(x=0, y=0, w=5, h=5, class_id=0, score=0.1, points=[], angle=-9999),
            ]

    class YOLOv8(YOLO11):
        pass

    class YOLOv5(_BaseDet):
        def detect(self, img, conf_th=0.5, iou_th=0.45, fit=None):
            calls["detect"].append(("YOLOv5", img.format(), conf_th, iou_th, fit))
            return [SimpleNamespace(x=2, y=3, w=8, h=8, class_id=0, score=0.7, points=[])]

    class HandLandmarks:
        # Per MaixCDK maix_nn_hand_landmarks.hpp: constructor takes NO dual_buff!
        def __init__(self, path):
            calls["init"].append(("HandLandmarks", path, None))
            self.labels = ["hand"]

        def input_format(self):
            return fmt_val

        def input_width(self):
            return 224

        def input_height(self):
            return 224

        def detect(self, img, conf_th=0.5, iou_th=0.45, fit=None):
            pts = [0] * 8 + [10, 20, 90]
            return [SimpleNamespace(x=1, y=1, w=50, h=50, class_id=0, score=0.9, points=pts)]

    class Classifier(_BaseDet):
        def __init__(self, path, dual_buff=True):
            super().__init__(path, dual_buff=dual_buff)
            self.labels = []  # Let MUD labels take effect

        def classify(self, img, fit=None):
            calls["classify"].append((img.format(), fit))
            return [(0, 0.9), (1, 0.1)]

    nn.YOLO11 = YOLO11
    nn.YOLOv8 = YOLOv8
    nn.YOLOv5 = YOLOv5
    nn.HandLandmarks = HandLandmarks
    nn.Classifier = Classifier
    maix.nn = nn
    maix.image = image

    monkeypatch.setitem(sys.modules, "maix", maix)
    monkeypatch.setitem(sys.modules, "maix.nn", nn)
    monkeypatch.setitem(sys.modules, "maix.image", image)
    return image, calls


def _write_mud(path: Path, model_type: str, labels: str = "steelball") -> str:
    path.write_text(
        "[basic]\n"
        "type = axmodel\n"
        "model = m.axmodel\n"
        "\n"
        "[extra]\n"
        f"model_type = {model_type}\n"
        f"labels = {labels}\n",
        encoding="utf-8",
    )
    return str(path)


def test_maix_nn_yolo11_zero_copy_native_and_post_filter(monkeypatch, tmp_path):
    image, calls = _install_fake_maix(monkeypatch, expected_fmt="FMT_RGB888")
    mud = _write_mud(tmp_path / "det.mud", "yolo11")

    mgr = ModelManager(default_backend="maix_nn")
    mgr.register(
        ModelSpec(
            name="det",
            model=mud,
            warmup=True,
            runtime={"dual_buff": False, "fit": "contain"},
        )
    )
    mgr.switch("det")

    native = image.Image(64, 64, image.Format.FMT_RGB888)
    pkt = FramePacket(data=np.zeros((64, 64, 3), dtype=np.uint8), color="rgb", native=native)

    with mgr.use(DetectorTask) as det:
        res = det.detect(pkt, conf_th=0.3, iou_th=0.4)

    assert res.ok
    assert len(res.data) == 1  # score=0.1 filtered out
    d = res.data[0]
    assert d.label == "steelball"
    assert len(d.keypoints) == 2  # YOLO11 stride=2 verified from MaixCDK
    assert (d.keypoints[0].x, d.keypoints[0].y) == (1.0, 2.0)
    assert calls["to_format"] == []
    # Only the 1 warmup call used cv2image; live native packet skipped cv2image completely!
    assert len(calls["cv2image"]) == 1


def test_maix_nn_converts_mismatched_native_and_contiguous_numpy(monkeypatch, tmp_path):
    image, calls = _install_fake_maix(monkeypatch, expected_fmt="FMT_BGR888")
    mud = _write_mud(tmp_path / "det.mud", "yolov5")

    mgr = ModelManager(default_backend="maix_nn")
    mgr.register(ModelSpec(name="det", model=mud))
    mgr.switch("det")

    # 1) Native with wrong format triggers to_format(FMT_BGR888)
    native_rgb = image.Image(32, 32, image.Format.FMT_RGB888)
    with mgr.use(DetectorTask) as det:
        res1 = det.detect(FramePacket(data=None, color="rgb", native=native_rgb))
    assert res1.ok
    assert calls["to_format"] == [image.Format.FMT_BGR888]

    # 2) RGB numpy without native converts to contiguous BGR before cv2image(bgr=True, copy=False)
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    with mgr.use(DetectorTask) as det:
        res2 = det.detect(FramePacket(data=rgb, color="rgb"))
    assert res2.ok
    shape, is_contig, bgr_flag, copy_flag = calls["cv2image"][-1]
    assert shape == (32, 32, 3)
    assert is_contig is True
    assert bgr_flag is True
    assert copy_flag is False


def test_maix_nn_hand_landmarks_omits_dual_buff_and_parses_stride3(monkeypatch, tmp_path):
    _, calls = _install_fake_maix(monkeypatch)
    mud = _write_mud(tmp_path / "hand.mud", "hand_landmarks", labels="hand")

    mgr = ModelManager(default_backend="maix_nn")
    mgr.register(ModelSpec(name="hand", model=mud, runtime={"dual_buff": True}))
    mgr.switch("hand")

    assert calls["init"][-1] == ("HandLandmarks", mud, None)
    with mgr.use(DetectorTask) as det:
        res = det.detect(np.zeros((64, 64, 3), dtype=np.uint8))
    assert res.ok
    assert len(res.data[0].keypoints) == 1
    assert (res.data[0].keypoints[0].x, res.data[0].keypoints[0].y, res.data[0].keypoints[0].score) == (10.0, 20.0, 90.0)


def test_maix_nn_classifier_and_error_contracts(monkeypatch, tmp_path):
    _install_fake_maix(monkeypatch)
    cls_mud = _write_mud(tmp_path / "cls.mud", "classifier", labels="cat,dog")

    mgr = ModelManager(default_backend="maix_nn")
    mgr.register(ModelSpec(name="cls", model=cls_mud, task="classify"))
    mgr.switch("cls")

    with mgr.use(ClassifierTask) as clf:
        res = clf.classify(np.zeros((32, 32, 3), dtype=np.uint8), top_k=1)
    assert res.ok
    assert len(res.data) == 1
    assert res.data[0].label == "cat"

    # Unknown MUD family -> ModelConfigError(E_MODEL_TYPE_UNSUPPORTED)
    bad_mud = _write_mud(tmp_path / "bad.mud", "yolov99")
    mgr.register(ModelSpec(name="bad", model=bad_mud))
    with pytest.raises(ModelConfigError) as exc1:
        mgr.switch("bad")
    assert exc1.value.code == E_MODEL_TYPE_UNSUPPORTED

    # Missing file -> ModelLoadError(E_MODEL_LOAD_FAILED)
    mgr.register(ModelSpec(name="missing", model=str(tmp_path / "missing.mud")))
    with pytest.raises(ModelLoadError) as exc2:
        mgr.switch("missing")
    assert exc2.value.code == E_MODEL_LOAD_FAILED


def _build_tiny_yolo_onnx(path: Path) -> Path:
    """Create a minimal valid ONNX model producing (1, 5, 2) YOLO detections."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    # Constant output: 2 candidate boxes in (1, 5, 2) = [cx, cy, w, h, score]
    # Box 0: center (8, 8), size (6, 6), score 0.9 -> valid detection
    # Box 1: center (2, 2), size (2, 2), score 0.1 -> below conf_th
    out_arr = np.array(
        [
            [
                [8.0, 2.0],
                [8.0, 2.0],
                [6.0, 2.0],
                [6.0, 2.0],
                [0.9, 0.1],
            ]
        ],
        dtype=np.float32,
    )
    const_tensor = numpy_helper.from_array(out_arr, name="const_pred")
    # Also reference input via 0 * ReduceSum(images) so ORT binds 'images' cleanly
    zero_const = numpy_helper.from_array(np.array([0.0], dtype=np.float32), name="zero")
    sum_node = helper.make_node("ReduceSum", inputs=["images"], outputs=["img_sum"], keepdims=0)
    mul_node = helper.make_node("Mul", inputs=["img_sum", "zero"], outputs=["zero_scalar"])
    add_node = helper.make_node("Add", inputs=["const_pred", "zero_scalar"], outputs=["output0"])
    graph = helper.make_graph(
        [sum_node, mul_node, add_node],
        "tiny_yolo",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 2])],
        initializer=[const_tensor, zero_const],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))
    return path


def test_tensor_backend_machine_and_processor_integration(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")

    onnx_path = _build_tiny_yolo_onnx(tmp_path / "model" / "tiny.onnx")
    manifest = write_manifest(
        tmp_path / "model",
        "onnxruntime",
        onnx_artifact(),
        name="tiny",
        labels=("ball",),
        size=(16, 16),
        color="rgb",
    )
    cfg_path = tmp_path / "project_config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "platform": "linux",
                "display_enabled": False,
                "cameras": [],
                "uart_defaults": {"port": "auto", "baudrate": 921600},
                "ai": {
                    "backend": "onnxruntime",
                    "switch_timeout_ms": 1000,
                    "models": [
                        {
                            "name": "tiny",
                            "model": str(onnx_path),
                            "manifest": str(manifest),
                            "preload": True,
                            "warmup": True,
                        }
                    ],
                    "active": "tiny",
                },
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    from framework.hal import Machine
    from modules.zw_opencv_module.processors.ai_inference_processor import (
        AIInferenceProcessor,
    )

    machine = Machine.create(str(cfg_path))
    try:
        assert machine.model_manager is not None
        assert machine.model_manager.active_model == "tiny"
        assert machine.ai is not None and machine.ai.loaded

        proc = AIInferenceProcessor("ai_inference")
        proc.set_model_manager(machine.model_manager)

        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        vr = proc.process(frame, context={})
        assert vr.success is True
        assert vr.result_data["model"] == "tiny"
        dets = vr.result_data["detections"]
        assert len(dets) == 1
        assert dets[0].label == "ball"
        assert dets[0].w > 0 and dets[0].h > 0
    finally:
        machine.close()


def test_machine_rejects_unregistered_backend_at_startup(tmp_path):
    from framework.hal import Machine

    cfg_path = tmp_path / "project_config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "platform": "linux",
                "display_enabled": False,
                "cameras": [],
                "ai": {"backend": "no_such_backend", "models": []},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    with pytest.raises(ModelConfigError) as exc:
        Machine.create(str(cfg_path))
    assert exc.value.code == E_BACKEND_UNAVAILABLE


def test_maix_nn_malformed_keypoints_raises_contract_error(monkeypatch, tmp_path):
    _install_fake_maix(monkeypatch)
    mud = _write_mud(tmp_path / "det.mud", "yolo11")

    mgr = ModelManager(default_backend="maix_nn")
    mgr.register(ModelSpec(name="det", model=mud))
    mgr.switch("det")

    with mgr.use(DetectorTask) as det:
        # Inject odd-length points (not divisible by stride 2)
        det._model.detect = lambda img, **kw: [
            SimpleNamespace(x=1, y=1, w=10, h=10, class_id=0, score=0.9, points=[1, 2, 3], angle=-9999)
        ]
        with pytest.raises(ContractError) as exc:
            det.detect(np.zeros((32, 32, 3), dtype=np.uint8))
        assert exc.value.code == E_OUTPUT_LAYOUT_MISMATCH


def test_parse_mud_metadata_handles_long_80_class_inline_labels(monkeypatch, tmp_path):
    from framework.ai.backends.maix_nn import parse_mud_metadata

    coco_80 = ", ".join(f"class_{i}" for i in range(80))
    assert len(coco_80) > 600
    mud = _write_mud(tmp_path / "yolo11n.mud", "yolo11", labels=coco_80)

    def _raise_enametoolong(self, *args, **kwargs):
        raise OSError(36, "File name too long")

    monkeypatch.setattr(Path, "is_file", _raise_enametoolong)
    model_type, labels, _ = parse_mud_metadata(mud)
    assert model_type == "yolo11"
    assert len(labels) == 80
    assert labels[0] == "class_0"
    assert labels[-1] == "class_79"


def test_vision_manager_adjust_exposure_runs_without_attribute_error(tmp_path):
    from modules.zw_opencv_module.vision_manager import VisionManager

    gains = []
    cam = SimpleNamespace(
        camera_id="main",
        last_rgb=np.full((20, 20, 3), 20, dtype=np.uint8),
        last_frame=None,
        last_gain=200,
        set_gain=lambda v: gains.append(v),
        aec_config={"enabled": True, "target_mean": 120, "adjust_interval_frames": 1},
    )
    hub = SimpleNamespace(get=lambda cid: cam if cid == "main" else None)

    vm = VisionManager(camera_hub=hub, config_path=str(tmp_path / "missing.yaml"))
    vm._aec_enabled = True
    vm._aec_cam_id = "main"
    vm._aec_cfg = cam.aec_config
    vm._adjust_exposure()
    assert len(gains) == 1 and gains[0] > 200
