from __future__ import annotations

import os
from typing import Any, Optional

from framework.runtime.descriptor import DomainContext


class PerceptionModule:
    """RuntimeModule wrapper managing VisionManager inside a domain."""

    def __init__(self) -> None:
        self._vm: Optional[Any] = None
        self._ctx: Optional[DomainContext] = None

    def setup(self, ctx: DomainContext) -> None:
        from modules.zw_opencv_module import configure_opencv_threads
        from modules.zw_opencv_module.vision_manager import VisionManager

        self._ctx = ctx
        threads = ctx.runtime.get("opencv_threads")
        if threads is None and isinstance(ctx.config, dict):
            threads = (ctx.config.get("cpu_affinity") or {}).get("opencv_threads")
        configure_opencv_threads(threads)

        config_path = os.path.join(
            os.path.dirname(__file__), "config", "vision_config.yaml"
        )
        self._vm = VisionManager(
            camera_hub=ctx.machine.camera_hub,
            config_path=config_path,
            ai=getattr(ctx.machine, "ai", None),
            model_manager=getattr(ctx.machine, "model_manager", None),
            canvas_factory=getattr(ctx.machine, "canvas_factory", None),
        )
        if ctx.event_bus is not None:
            self._vm.set_event_bus(ctx.event_bus)
        if ctx.wdt_feed is not None:
            self._vm.set_wdt_feed(ctx.wdt_feed)

    def start(self) -> None:
        if self._vm is not None:
            self._vm.start(spawn_thread=False)

    def step(self) -> bool:
        if self._vm is None:
            return False
        return bool(self._vm.step_once())

    def stop(self) -> None:
        if self._vm is not None:
            self._vm.release()
            self._vm = None

    def get_vision_manager(self) -> Optional[Any]:
        return self._vm
