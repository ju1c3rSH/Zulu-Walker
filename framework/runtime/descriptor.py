from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Protocol, runtime_checkable

if TYPE_CHECKING:
    from framework.runtime.channels import ChannelRegistry

IsolationMode = Literal["in_process", "thread", "process"]


def _empty_channel_registry() -> ChannelRegistry:
    from framework.runtime.channels import ChannelRegistry

    return ChannelRegistry()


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
    interval_s: Optional[float] = None


@dataclass(slots=True)
class DomainContext:
    domain_name: str
    machine: Any
    event_bus: Any = None
    config: dict[str, Any] = field(default_factory=dict)
    runtime: dict[str, Any] = field(default_factory=dict)
    channels: ChannelRegistry = field(default_factory=_empty_channel_registry)
    wdt_feed: Callable[[], None] = field(default=lambda: None)


@runtime_checkable
class RuntimeModule(Protocol):
    def setup(self, ctx: DomainContext) -> None: ...
    def start(self) -> None: ...
    def step(self) -> bool: ...
    def stop(self) -> None: ...
