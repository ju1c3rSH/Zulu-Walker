from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional, Protocol, runtime_checkable

IsolationMode = Literal["in_process", "thread", "process"]


@dataclass(frozen=True, slots=True)
class ModuleDescriptor:
    name: str
    entrypoint: str
    platforms: tuple[str, ...] = ()
    default_domain: str = "core"
    hal_requires: tuple[str, ...] = ()
    hal_optional: tuple[str, ...] = ()
    depends_on: tuple[str, ...] = ()
    config_key: Optional[str] = None


@dataclass(slots=True)
class DomainContext:
    domain_name: str
    machine: Any
    event_bus: Any = None
    config: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)
    channels: dict[str, Any] = field(default_factory=dict)
    wdt_feed: Callable[[], None] = field(default=lambda: None)


@runtime_checkable
class RuntimeModule(Protocol):
    def setup(self, ctx: DomainContext) -> None: ...
    def start(self) -> None: ...
    def step(self) -> bool: ...
    def stop(self) -> None: ...
