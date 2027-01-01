from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Optional

from framework.runtime.descriptor import IsolationMode, ModuleDescriptor

ChannelKind = Literal["slot", "frame_slot", "cmd_queue", "event_bridge"]
RestartPolicy = Literal["never", "backoff"]


@dataclass(frozen=True, slots=True)
class DomainExitedEvent:
    domain: str
    critical: bool
    reason: str


@dataclass(frozen=True, slots=True)
class ChannelSpec:
    name: str
    kind: ChannelKind
    codec: str = "json"
    bytes: int = 4096
    max_bytes: int = 1280 * 720 * 3
    size_from_camera: Optional[str] = None
    maxlen: int = 64
    events: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LinkSpec:
    channel: str
    writers: tuple[str, ...]
    readers: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DomainSpec:
    name: str
    mode: IsolationMode
    cores: tuple[int, ...] = ()
    critical: bool = False
    startup_timeout_s: float = 15.0
    heartbeat_timeout_s: float = 3.0
    tick_delay_s: float = 0.005
    tick_idle_s: float = 0.001
    tick_hz: Optional[float] = None
    restart_policy: RestartPolicy = "never"
    runtime: dict[str, Any] = field(default_factory=dict)
    resources: tuple[str, ...] = ()
    channels: dict[str, ChannelSpec] = field(default_factory=dict)


@dataclass(slots=True)
class RuntimePlan:
    platform: str
    domains: dict[str, DomainSpec]
    modules_by_domain: dict[str, list[ModuleDescriptor]]
    raw_config: dict[str, Any]
    links: tuple[LinkSpec, ...] = ()
