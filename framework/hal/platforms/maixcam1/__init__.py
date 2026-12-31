from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

from framework.hal.interface import AIInference

if TYPE_CHECKING:
    from .ai import MaixCam1AI
    from .battery import MaixCam1Battery
    from .camera import MaixCam1Camera
    from .display import MaixCam1Display
    from .uart import MaixCam1Uart

SUPPORTS_PROCESS = False


def create_exit_check():
    from maix import app as _app

    return _app.need_exit


def create_camera(source, width: int = 640, height: int = 480, **kwargs) -> MaixCam1Camera:
    from .camera import MaixCam1Camera

    camera_id = kwargs.pop("camera_id", str(source))
    fps = kwargs.pop("fps", None)
    buff_num = kwargs.pop("camera_stream_queue_size", 2)
    focal_length_mm = kwargs.pop("focal_length_mm", None)
    sensor_width_mm = kwargs.pop("sensor_width_mm", None)
    sensor_height_mm = kwargs.pop("sensor_height_mm", None)
    kwargs.pop("exposure_us", None)
    kwargs.pop("gain", None)
    kwargs.pop("aec", None)
    return MaixCam1Camera(
        source=source,
        width=width,
        height=height,
        fps=fps,
        camera_id=camera_id,
        buff_num=buff_num,
        focal_length_mm=focal_length_mm,
        sensor_width_mm=sensor_width_mm,
        sensor_height_mm=sensor_height_mm,
    )


def create_display() -> MaixCam1Display:
    from .display import MaixCam1Display

    return MaixCam1Display()


def create_uart(port: str, baudrate: int = 115200) -> MaixCam1Uart:
    from .uart import MaixCam1Uart

    return MaixCam1Uart(port=port, baudrate=baudrate)


def create_ai(
    engine: str = "",
    *,
    switch_timeout_ms: Optional[int] = None,
    frame: Any = None,
    runtime_options: Optional[dict] = None,
) -> AIInference:
    if not engine:
        from .ai import MaixCam1AI

        return MaixCam1AI()

    from framework.hal.platforms.frame_spec import frame_spec_from_config
    from framework.inference.facade import DEFAULT_SWITCH_TIMEOUT_MS, AIFacade

    return AIFacade(
        engine,
        switch_timeout_ms=(
            DEFAULT_SWITCH_TIMEOUT_MS
            if switch_timeout_ms is None
            else switch_timeout_ms
        ),
        frame_spec=frame_spec_from_config(frame),
        runtime_options=runtime_options,
    )


def create_canvas(frame):
    from framework.hal.platforms.maix_canvas import MaixCanvas

    return MaixCanvas(frame)


def create_battery() -> MaixCam1Battery:
    from .battery import MaixCam1Battery

    return MaixCam1Battery()


_LAZY_CLASSES = {
    "MaixCam1AI": ".ai",
    "MaixCam1Battery": ".battery",
    "MaixCam1Camera": ".camera",
    "MaixCam1Display": ".display",
    "MaixCam1Uart": ".uart",
}


def __getattr__(name: str):
    if name in _LAZY_CLASSES:
        import importlib

        mod = importlib.import_module(_LAZY_CLASSES[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "SUPPORTS_PROCESS",
    "create_ai",
    "create_battery",
    "create_camera",
    "create_canvas",
    "create_display",
    "create_exit_check",
    "create_uart",
]
