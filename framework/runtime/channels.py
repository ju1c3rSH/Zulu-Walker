from __future__ import annotations

import importlib
import time
from typing import Any, Optional

from framework.cmd_queue import Cmd, CmdQueue
from framework.ipc.codec import SlotCodec
from framework.ipc.shm_slot import ShmSnapshot
from framework.slot import Slot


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
    """In-memory ``Slot`` channel presenting the same read/write interface as ``ShmSlotChannel``."""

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
    """Cross-process ``ShmSeqLockSlot`` wrapper with late-bindable ``SlotCodec``."""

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
    """In-memory frame mailbox matching ``ShmDoubleBufferSlot.write_frame/read_frame``."""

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
    """In-process command channel wrapping ``CmdQueue`` with ``send``/``drain`` API."""

    def __init__(self, maxlen: int = 64) -> None:
        self._queue = CmdQueue(maxlen=maxlen)

    def send(self, cmd: Cmd, *, replace: bool = False) -> bool:
        return self._queue.put(cmd, replace=replace)

    def drain(self) -> list[Cmd]:
        return self._queue.drain()

    def __len__(self) -> int:
        return len(self._queue)


class InProcessEventBridge:
    """In-process event emitter publishing whitelisted events to the core ``EventBus``."""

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
