from __future__ import annotations

import os
from typing import Any, Optional

from framework.hal import Machine

_module_dir = os.path.dirname(__file__)
_vision_manager: Optional[Any] = None
_legacy_shim: Optional[Any] = None
_running: bool = False


def configure_opencv_threads(threads: Optional[int] = None) -> None:
    import cv2

    n = int(threads) if threads is not None and int(threads) > 0 else 1
    try:
        cv2.setNumThreads(n)
    except Exception:
        pass


def init(machine: Machine, event_bus=None, wdt_feed=None, vision_proxy=None, **kwargs) -> None:
    global _vision_manager, _legacy_shim
    if vision_proxy is not None:
        # Process mode: Control keeps the IPC proxy instead of importing cv2/VisionManager.
        _vision_manager = vision_proxy
        _legacy_shim = None
        return

    from .vision_manager import VisionManager, _LegacyCameraManagerShim

    cfg = kwargs.get("config") or {}
    threads = (cfg.get("cpu_affinity") or {}).get("opencv_threads") if isinstance(cfg, dict) else None
    configure_opencv_threads(threads)

    config_path = os.path.join(_module_dir, "config", "vision_config.yaml")
    _vision_manager = VisionManager(
        camera_hub=machine.camera_hub,
        config_path=config_path,
        ai=machine.ai,
        model_manager=getattr(machine, "model_manager", None),
        canvas_factory=getattr(machine, "canvas_factory", None),
    )
    if event_bus is not None:
        _vision_manager.set_event_bus(event_bus)
    if wdt_feed is not None:
        _vision_manager.set_wdt_feed(wdt_feed)
    _legacy_shim = _LegacyCameraManagerShim(_vision_manager)


def start() -> None:
    global _running
    if _vision_manager is None:
        return
    _vision_manager.start()
    _running = True


def loop() -> None:
    poll = getattr(_vision_manager, "poll_events", None)
    if callable(poll):
        poll()


def stop() -> None:
    global _running, _vision_manager, _legacy_shim
    _running = False
    _legacy_shim = None
    if _vision_manager is not None:
        _vision_manager.release()
        _vision_manager = None


def get_vision_manager() -> Optional[Any]:
    return _vision_manager


def get_camera_manager():
    return _legacy_shim


def set_event_bus(bus) -> None:
    if _vision_manager is not None and hasattr(_vision_manager, "set_event_bus"):
        _vision_manager.set_event_bus(bus)


def get_all_results():
    if _vision_manager:
        return _vision_manager.get_all_results()
    return {}
