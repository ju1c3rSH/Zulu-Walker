"""Unified VisionPort contract shared by VisionManager and ProcessVisionProxy."""

from __future__ import annotations

from typing import Any, Dict, Optional, Protocol, runtime_checkable


@runtime_checkable
class VisionPort(Protocol):
    @property
    def results_gen(self) -> int:
        ...

    def start(self) -> None:
        ...

    def stop(self) -> None:
        ...

    def release(self) -> None:
        ...

    def is_alive(self) -> bool:
        ...

    def get_results(self, pipeline_id: str = "main") -> Dict[str, Any]:
        ...

    def get_all_results(self) -> Dict[str, Dict[str, Any]]:
        ...

    def get_pipeline_fps(self, pipeline_id: str) -> float:
        ...

    def get_composed(self) -> Any:
        ...

    def enable_task(self, pipeline_id: str, task_name: str) -> bool:
        ...

    def disable_task(self, pipeline_id: str, task_name: str) -> bool:
        ...

    def set_task_enabled(self, pipeline_id: str, task_name: str, enabled: bool) -> bool:
        ...

    def set_render_enabled(self, enabled: Optional[bool]) -> None:
        ...

    def set_display_cadence_ms(self, interval_ms: Optional[float]) -> None:
        ...
