"""Tests for unified Camera.frame_serial contract and PipelineCamera freshness gate."""

from __future__ import annotations

import queue
import numpy as np

from framework.hal.camera_hub import CameraHub, SerialTrackedCamera
from framework.hal.interface import Camera
from modules.zw_opencv_module.pipeline_camera import PipelineCamera


class _BareCamera:
    """Minimal camera stub without a native frame_serial attribute."""

    camera_id = "bare"
    last_raw = None
    fps = 30.0

    def __init__(self, frames):
        self._frames = list(frames)

    def read(self):
        return self._frames.pop(0) if self._frames else None

    def read_raw(self):
        return self.read()

    def release(self) -> None:
        pass

    def set(self, prop_id: int, value) -> bool:
        return True


def test_camera_hub_wraps_missing_frame_serial(monkeypatch) -> None:
    f1 = np.zeros((8, 8, 3), dtype=np.uint8)
    stub = _BareCamera([f1, None])
    hub = CameraHub("mock")
    hub._platform_module = type("_Mod", (), {"create_camera": staticmethod(lambda **kw: stub)})

    cam = hub.open("main", 0)
    assert isinstance(cam, SerialTrackedCamera)
    assert isinstance(cam, Camera)
    assert cam.frame_serial == 0

    assert cam.read_raw() is f1
    assert cam.frame_serial == 1
    assert cam.read_raw() is None
    assert cam.frame_serial == 1


def test_camera_hub_keeps_native_frame_serial() -> None:
    from framework.hal.platforms.mock.camera import MockCamera

    native = MockCamera("native")
    hub = CameraHub("mock")
    hub._platform_module = type("_Mod", (), {"create_camera": staticmethod(lambda **kw: native)})

    cam = hub.open("main", 0)
    assert cam is native
    assert isinstance(cam, Camera)
    assert cam.frame_serial == 0
    cam.read_raw()
    assert cam.frame_serial == 1


def test_pipeline_short_circuits_on_none_without_rerunning_tasks() -> None:
    f1 = np.ones((16, 16, 3), dtype=np.uint8)
    cam = SerialTrackedCamera(_BareCamera([f1, None, None]))
    pipe = PipelineCamera("main", cam, task_configs=[])

    calls = 0

    def _run_tasks(frame, context=None):
        nonlocal calls
        calls += 1
        return frame, {}

    pipe.task_manager.run_tasks_serial = _run_tasks

    out1, _ = pipe.process_frame()
    assert out1 is f1
    assert calls == 1

    out2, res2 = pipe.process_frame()
    assert out2 is None and res2 == {}
    assert calls == 1


def test_pipeline_skips_repeated_cached_buffer_with_same_serial() -> None:
    f1 = np.ones((16, 16, 3), dtype=np.uint8)

    class _FrozenSerialCamera:
        camera_id = "frozen"
        last_raw = None
        fps = 30.0
        frame_serial = 5

        def read(self):
            return f1

        def read_raw(self):
            return f1

        def release(self) -> None:
            pass

        def set(self, prop_id: int, value) -> bool:
            return True

    pipe = PipelineCamera("main", _FrozenSerialCamera(), task_configs=[])
    calls = 0

    def _run_tasks(frame, context=None):
        nonlocal calls
        calls += 1
        return frame, {}

    pipe.task_manager.run_tasks_serial = _run_tasks

    pipe.process_frame()
    pipe.process_frame()
    assert calls == 1


def test_linux_camera_capture_serial_and_queued_frames() -> None:
    pytest_cv2 = __import__("pytest").importorskip("cv2")
    assert pytest_cv2 is not None
    from framework.hal.platforms.linux.camera import LinuxCamera

    cam = LinuxCamera("main", 0, queue_size=2)
    assert cam.frame_serial == 0

    f1 = np.zeros((8, 8, 3), dtype=np.uint8)
    f2 = np.ones((8, 8, 3), dtype=np.uint8)

    class _FakeCap:
        def __init__(self, seq):
            self._seq = list(seq)

        def isOpened(self):
            return True

        def read(self):
            if self._seq:
                return True, self._seq.pop(0)
            cam._running = False
            return False, None

    cam._cap = _FakeCap([f1, f2])
    cam._running = True
    cam._consecutive_failures = 0
    cam._reconnect_threshold = 999
    cam._capture_loop()

    assert cam.frame_serial == 2
    assert cam.last_frame is f2

    pipe = PipelineCamera("main", cam, task_configs=[])
    seen = []

    def _run_tasks(frame, context=None):
        seen.append(frame)
        return frame, {}

    pipe.task_manager.run_tasks_serial = _run_tasks

    pipe.process_frame()
    pipe.process_frame()
    pipe.process_frame()
    assert seen == [f1, f2]
