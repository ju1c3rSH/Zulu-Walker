from __future__ import annotations

import importlib
import time
from typing import Any, Generic, Mapping, Optional, Protocol, TypeVar, runtime_checkable

from framework.cmd_queue import Cmd, CmdQueue
from framework.ipc.codec import SlotCodec
from framework.ipc.shm_slot import ShmSnapshot
from framework.runtime.spec import ChannelKind
from framework.runtime.topology import TopologyPlan
from framework.slot import Slot

T = TypeVar("T")


@runtime_checkable
class SlotWriter(Protocol[T]):
    def bind_codec(self, codec: SlotCodec[Any]) -> None: ...
    def publish(self, value: T, *, hb_ns: Optional[int] = None, flags: int = 0) -> int: ...


@runtime_checkable
class SlotReader(Protocol[T]):
    def bind_codec(self, codec: SlotCodec[Any]) -> None: ...
    def read(self, seen_seq: int = 0) -> Optional[ShmSnapshot[T]]: ...
    def latest(self) -> Optional[ShmSnapshot[T]]: ...


@runtime_checkable
class FrameWriter(Protocol):
    def write_frame(self, frame: Any, frame_serial: int, *, pixfmt: int = 0) -> int: ...


@runtime_checkable
class FrameReader(Protocol):
    def read_frame(self, seen_seq: int = 0) -> Optional[tuple[int, int, Any]]: ...
    def read_frame_with_fmt(self, seen_seq: int = 0) -> Optional[tuple[int, int, int, Any]]: ...


@runtime_checkable
class CmdSender(Protocol):
    def send(self, cmd: Cmd, *, replace: bool = False) -> bool: ...


@runtime_checkable
class CmdReceiver(Protocol):
    def drain(self) -> list[Cmd]: ...


@runtime_checkable
class EventPublisher(Protocol):
    def emit(self, event: Any) -> bool: ...


class _SlotWriteView(Generic[T]):
    __slots__ = ("_ch",)

    def __init__(self, ch: Any) -> None:
        self._ch = ch

    def bind_codec(self, codec: SlotCodec[Any]) -> None:
        self._ch.bind_codec(codec)

    def publish(self, value: T, *, hb_ns: Optional[int] = None, flags: int = 0) -> int:
        return self._ch.publish(value, hb_ns=hb_ns, flags=flags)


class _SlotReadView(Generic[T]):
    __slots__ = ("_ch",)

    def __init__(self, ch: Any) -> None:
        self._ch = ch

    def bind_codec(self, codec: SlotCodec[Any]) -> None:
        self._ch.bind_codec(codec)

    def read(self, seen_seq: int = 0) -> Optional[ShmSnapshot[T]]:
        return self._ch.read(seen_seq=seen_seq)

    def latest(self) -> Optional[ShmSnapshot[T]]:
        return self._ch.latest()


class _FrameWriteView:
    __slots__ = ("_ch",)

    def __init__(self, ch: Any) -> None:
        self._ch = ch

    def write_frame(self, frame: Any, frame_serial: int, *, pixfmt: int = 0) -> int:
        return self._ch.write_frame(frame, frame_serial, pixfmt=pixfmt)


class _FrameReadView:
    __slots__ = ("_ch",)

    def __init__(self, ch: Any) -> None:
        self._ch = ch

    def read_frame(self, seen_seq: int = 0) -> Optional[tuple[int, int, Any]]:
        return self._ch.read_frame(seen_seq=seen_seq)

    def read_frame_with_fmt(self, seen_seq: int = 0) -> Optional[tuple[int, int, int, Any]]:
        return self._ch.read_frame_with_fmt(seen_seq=seen_seq)


class _CmdSendView:
    __slots__ = ("_ch",)

    def __init__(self, ch: Any) -> None:
        self._ch = ch

    def send(self, cmd: Cmd, *, replace: bool = False) -> bool:
        return self._ch.send(cmd, replace=replace)


class _CmdRecvView:
    __slots__ = ("_ch",)

    def __init__(self, ch: Any) -> None:
        self._ch = ch

    def drain(self) -> list[Cmd]:
        return self._ch.drain()


class _EventPublishView:
    __slots__ = ("_ch",)

    def __init__(self, ch: Any) -> None:
        self._ch = ch

    def emit(self, event: Any) -> bool:
        return self._ch.emit(event)


class ChannelRegistry:
    __slots__ = (
        "_slot_writers",
        "_slot_readers",
        "_frame_writers",
        "_frame_readers",
        "_cmd_senders",
        "_cmd_receivers",
        "_event_publishers",
        "_bound_names",
    )

    def __init__(
        self,
        *,
        slot_writers: Optional[Mapping[str, SlotWriter[Any]]] = None,
        slot_readers: Optional[Mapping[str, SlotReader[Any]]] = None,
        frame_writers: Optional[Mapping[str, FrameWriter]] = None,
        frame_readers: Optional[Mapping[str, FrameReader]] = None,
        cmd_senders: Optional[Mapping[str, CmdSender]] = None,
        cmd_receivers: Optional[Mapping[str, CmdReceiver]] = None,
        event_publishers: Optional[Mapping[str, EventPublisher]] = None,
    ) -> None:
        self._slot_writers: dict[str, SlotWriter[Any]] = dict(slot_writers or {})
        self._slot_readers: dict[str, SlotReader[Any]] = dict(slot_readers or {})
        self._frame_writers: dict[str, FrameWriter] = dict(frame_writers or {})
        self._frame_readers: dict[str, FrameReader] = dict(frame_readers or {})
        self._cmd_senders: dict[str, CmdSender] = dict(cmd_senders or {})
        self._cmd_receivers: dict[str, CmdReceiver] = dict(cmd_receivers or {})
        self._event_publishers: dict[str, EventPublisher] = dict(event_publishers or {})
        self._bound_names: frozenset[str] = frozenset(
            set(self._slot_writers)
            | set(self._slot_readers)
            | set(self._frame_writers)
            | set(self._frame_readers)
            | set(self._cmd_senders)
            | set(self._cmd_receivers)
            | set(self._event_publishers)
        )

    @property
    def bound_names(self) -> frozenset[str]:
        return self._bound_names

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._bound_names

    def __bool__(self) -> bool:
        return bool(self._bound_names)

    def _lookup(self, table: dict[str, Any], name: str, role: str) -> Any:
        if name in table:
            return table[name]
        if name in self._bound_names:
            raise PermissionError(f"Channel '{name}' does not grant {role} access")
        raise KeyError(f"Channel '{name}' is not bound in registry")

    def slot_writer(self, name: str) -> SlotWriter[Any]:
        return self._lookup(self._slot_writers, name, "slot_writer")

    def slot_reader(self, name: str) -> SlotReader[Any]:
        return self._lookup(self._slot_readers, name, "slot_reader")

    def frame_writer(self, name: str) -> FrameWriter:
        return self._lookup(self._frame_writers, name, "frame_writer")

    def frame_reader(self, name: str) -> FrameReader:
        return self._lookup(self._frame_readers, name, "frame_reader")

    def cmd_sender(self, name: str) -> CmdSender:
        return self._lookup(self._cmd_senders, name, "cmd_sender")

    def cmd_receiver(self, name: str) -> CmdReceiver:
        return self._lookup(self._cmd_receivers, name, "cmd_receiver")

    def event_publisher(self, name: str) -> EventPublisher:
        return self._lookup(self._event_publishers, name, "event_publisher")


def build_channel_registry(
    endpoint: str,
    raw_channels: Mapping[str, Any],
    topology: TopologyPlan,
) -> ChannelRegistry:
    roles = topology.endpoint_roles.get(endpoint, {})
    slot_writers: dict[str, SlotWriter[Any]] = {}
    slot_readers: dict[str, SlotReader[Any]] = {}
    frame_writers: dict[str, FrameWriter] = {}
    frame_readers: dict[str, FrameReader] = {}
    cmd_senders: dict[str, CmdSender] = {}
    cmd_receivers: dict[str, CmdReceiver] = {}
    event_publishers: dict[str, EventPublisher] = {}

    for ch_name, role in roles.items():
        if ch_name not in raw_channels:
            raise KeyError(f"Channel '{ch_name}' missing for endpoint '{endpoint}'")
        raw = raw_channels[ch_name]
        kind: ChannelKind = topology.channel_specs[ch_name].kind
        if kind == "slot":
            if role == "write":
                slot_writers[ch_name] = _SlotWriteView(raw)
            else:
                slot_readers[ch_name] = _SlotReadView(raw)
        elif kind == "frame_slot":
            if role == "write":
                frame_writers[ch_name] = _FrameWriteView(raw)
            else:
                frame_readers[ch_name] = _FrameReadView(raw)
        elif kind == "cmd_queue":
            if role == "write":
                cmd_senders[ch_name] = _CmdSendView(raw)
            else:
                cmd_receivers[ch_name] = _CmdRecvView(raw)
        elif kind == "event_bridge":
            if role == "write":
                event_publishers[ch_name] = _EventPublishView(raw)

    return ChannelRegistry(
        slot_writers=slot_writers,
        slot_readers=slot_readers,
        frame_writers=frame_writers,
        frame_readers=frame_readers,
        cmd_senders=cmd_senders,
        cmd_receivers=cmd_receivers,
        event_publishers=event_publishers,
    )


def _load_codec(codec_spec: str) -> Optional[SlotCodec[Any]]:
    if codec_spec in ("json", "bytes"):
        return None
    mod_path, sep, attr = codec_spec.partition(":")
    if not sep or not attr:
        raise ValueError(f"Invalid codec entrypoint {codec_spec!r}")
    mod = importlib.import_module(mod_path)
    target = getattr(mod, attr)
    return target() if callable(target) else target


class InProcessSlotChannel:
    def __init__(self) -> None:
        self._slot: Slot[Any] = Slot()
        self._last_hb_ns: int = 0

    def bind_codec(self, codec: SlotCodec[Any]) -> None:
        pass

    def publish(self, value: Any, *, hb_ns: Optional[int] = None, flags: int = 0) -> int:
        self._last_hb_ns = time.monotonic_ns() if hb_ns is None else int(hb_ns)
        return self._slot.publish((self._last_hb_ns, int(flags), value))

    def read(self, seen_seq: int = 0) -> Optional[ShmSnapshot[Any]]:
        stamped = self._slot.load(seen_seq)
        if stamped is None:
            return None
        hb_ns, flags, val = stamped.value
        return ShmSnapshot(seq=stamped.gen, hb_ns=hb_ns, flags=flags, value=val)

    def latest(self) -> Optional[ShmSnapshot[Any]]:
        stamped = self._slot.latest()
        if stamped is None:
            return None
        hb_ns, flags, val = stamped.value
        return ShmSnapshot(seq=stamped.gen, hb_ns=hb_ns, flags=flags, value=val)

    def close(self, *, unlink: bool = False) -> None:
        pass


class ShmSlotChannel:
    def __init__(self, shm_slot: Any, *, codec_spec: str = "json") -> None:
        self._shm = shm_slot
        loaded = _load_codec(codec_spec)
        if loaded is not None:
            self._shm._codec = loaded

    def bind_codec(self, codec: SlotCodec[Any]) -> None:
        self._shm._codec = codec

    def publish(self, value: Any, *, hb_ns: Optional[int] = None, flags: int = 0) -> int:
        return self._shm.write(value, hb_ns=hb_ns, flags=flags)

    def write_heartbeat(self, hb_ns: Optional[int] = None) -> None:
        self._shm.write_heartbeat(hb_ns=hb_ns)

    def read_heartbeat_ns(self) -> int:
        return self._shm.read_heartbeat_ns()

    def read(self, seen_seq: int = 0) -> Optional[ShmSnapshot[Any]]:
        return self._shm.read(seen_seq=seen_seq)

    def latest(self) -> Optional[ShmSnapshot[Any]]:
        return self._shm.latest()

    def close(self, *, unlink: bool = False) -> None:
        self._shm.close(unlink=unlink)


class InProcessFrameChannel:
    def __init__(self) -> None:
        self._slot: Slot[tuple[int, int, Any]] = Slot()

    def write_frame(self, frame: Any, frame_serial: int, *, pixfmt: int = 0) -> int:
        if frame is None:
            raise ValueError("Frame must not be None")
        fmt = int(pixfmt)
        if not (0 <= fmt <= 0xFF):
            raise ValueError(f"pixfmt must be in [0, 255], got {pixfmt!r}")
        return self._slot.publish((int(frame_serial), fmt, frame))

    def read_frame_with_fmt(self, seen_seq: int = 0) -> Optional[tuple[int, int, int, Any]]:
        stamped = self._slot.load(seen_seq)
        if stamped is None:
            return None
        frame_serial, pixfmt, frame = stamped.value
        return (stamped.gen, frame_serial, pixfmt, frame)

    def read_frame(self, seen_seq: int = 0) -> Optional[tuple[int, int, Any]]:
        res = self.read_frame_with_fmt(seen_seq=seen_seq)
        if res is None:
            return None
        seq, frame_serial, _pixfmt, frame = res
        return (seq, frame_serial, frame)

    def close(self, *, unlink: bool = False) -> None:
        pass


class InProcessCmdChannel:
    def __init__(self, maxlen: int = 64) -> None:
        self._queue = CmdQueue(maxlen=maxlen)

    def send(self, cmd: Cmd, *, replace: bool = False) -> bool:
        return self._queue.put(cmd, replace=replace)

    def drain(self) -> list[Cmd]:
        return self._queue.drain()

    def __len__(self) -> int:
        return len(self._queue)


class InProcessEventBridge:
    def __init__(self, event_bus: Any, *, allowlist: Optional[tuple[str, ...]] = None) -> None:
        self._bus = event_bus
        self._allowlist = frozenset(allowlist) if allowlist else None

    def emit(self, event: Any) -> bool:
        if self._allowlist is not None:
            name = event if isinstance(event, str) else type(event).__name__
            if name not in self._allowlist:
                raise ValueError(f"Event {name!r} is not in allowlist")
        if self._bus is None:
            raise ValueError("InProcessEventBridge has no bound event_bus")
        self._bus.publish(event)
        return True
