from __future__ import annotations

import os
import struct
import time
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Generic, Optional, TypeVar

from framework.ipc.codec import SlotCodec, resolve_slot_codec

T = TypeVar("T")

DEFAULT_SHM_PREFIX = "zw_"
DEFAULT_SLOT_BYTES = 4096

# seq (Q), hb_seq (Q), hb_ns (Q), payload_len (I), flags (I) -> 32 B
_SLOT_HDR_STRUCT = struct.Struct("<QQQII")
_SEQ_STRUCT = struct.Struct("<Q")
_SLOT_HDR_SIZE = _SLOT_HDR_STRUCT.size

# seq (Q), frame_serial (Q), slot_bytes (I), width (I), channels (B), active_idx (B), pad (2x), height (I) -> 32 B
_FRAME_HDR_STRUCT = struct.Struct("<QQIIBB2xI")


@dataclass(frozen=True, slots=True)
class ShmSnapshot(Generic[T]):
    """Snapshot returned by ``ShmSeqLockSlot.read()``."""

    seq: int
    hb_ns: int
    flags: int
    value: T


class ShmSeqLockSlot(Generic[T]):
    """Generic lock-free SeqLock SharedMemory slot with built-in heartbeat."""

    def __init__(
        self,
        *,
        size: int = DEFAULT_SLOT_BYTES,
        codec: str | SlotCodec[T] | None = None,
        name: Optional[str] = None,
        create: bool = True,
    ) -> None:
        self._codec: SlotCodec[Any] = resolve_slot_codec(codec)
        if create:
            alloc = max(_SLOT_HDR_SIZE + 64, int(size))
            if name is None:
                name = f"{DEFAULT_SHM_PREFIX}slot_{os.getpid()}_{time.monotonic_ns() & 0xFFFFFFFF:08x}"
            self._shm = SharedMemory(name=name, create=True, size=alloc)
            self._shm.buf[:alloc] = b"\x00" * alloc
            self.size = alloc
            self._owner = True
        else:
            if not name:
                raise ValueError("ShmSeqLockSlot(create=False) requires name")
            self._shm = SharedMemory(name=name, create=False)
            self.size = self._shm.size
            self._owner = False
        self.name = self._shm.name
        self.capacity = max(0, self.size - _SLOT_HDR_SIZE)
        self._write_seq = 0
        self._hb_seq = 0
        self._last_hb_ns = 0
        self._closed = False

    def write(
        self,
        value: T,
        *,
        hb_ns: Optional[int] = None,
        flags: int = 0,
    ) -> int:
        if self._closed:
            return self._write_seq
        buf = self._shm.buf
        odd_seq = self._write_seq + 1
        even_seq = self._write_seq + 2

        if hb_ns is None:
            hb_val = self._last_hb_ns
        else:
            hb_val = int(hb_ns)
            self._last_hb_ns = hb_val

        odd_hb = self._hb_seq + 1
        even_hb = self._hb_seq + 2

        _SLOT_HDR_STRUCT.pack_into(buf, 0, odd_seq, odd_hb, hb_val, 0, int(flags))
        payload_view = buf[_SLOT_HDR_SIZE : self.size]
        nbytes = self._codec.encode(value, payload_view)
        if nbytes < 0 or nbytes > self.capacity:
            raise BufferError(f"Encoded size {nbytes} out of range [0, {self.capacity}]")

        _SLOT_HDR_STRUCT.pack_into(buf, 0, odd_seq, even_hb, hb_val, nbytes, int(flags))
        _SEQ_STRUCT.pack_into(buf, 0, even_seq)
        self._hb_seq = even_hb
        self._write_seq = even_seq
        return even_seq

    def write_heartbeat(self, hb_ns: Optional[int] = None) -> None:
        """Update ``hb_ns`` without bumping payload ``seq``."""
        if self._closed:
            return
        buf = self._shm.buf
        hb_val = time.monotonic_ns() if hb_ns is None else int(hb_ns)
        self._last_hb_ns = hb_val
        odd_hb = self._hb_seq + 1
        even_hb = self._hb_seq + 2
        struct.pack_into("<QQ", buf, 8, odd_hb, hb_val)
        _SEQ_STRUCT.pack_into(buf, 8, even_hb)
        self._hb_seq = even_hb

    def read_heartbeat_ns(self) -> int:
        """Lock-free read of ``hb_ns`` without decoding payload."""
        if self._closed:
            return 0
        buf = self._shm.buf
        for _ in range(4):
            hb_s1, hb_ns = struct.unpack_from("<QQ", buf, 8)
            if hb_s1 & 1:
                continue
            hb_s2 = _SEQ_STRUCT.unpack_from(buf, 8)[0]
            if hb_s1 == hb_s2:
                return hb_ns
        return 0

    def read(self, seen_seq: int = 0) -> Optional[ShmSnapshot[T]]:
        """Return newest snapshot when ``seq > 0`` and differs from ``seen_seq``."""
        if self._closed:
            return None
        buf = self._shm.buf
        for _ in range(4):
            s1, _hb_s, hb_ns, nbytes, flags = _SLOT_HDR_STRUCT.unpack_from(buf, 0)
            if s1 == 0 or s1 == seen_seq:
                return None
            if s1 & 1:
                continue
            if nbytes > self.capacity:
                return None
            raw_copy = bytes(buf[_SLOT_HDR_SIZE : _SLOT_HDR_SIZE + nbytes])
            s2 = _SEQ_STRUCT.unpack_from(buf, 0)[0]
            if s1 != s2:
                continue
            val = self._codec.decode(memoryview(raw_copy))
            return ShmSnapshot(seq=s1, hb_ns=hb_ns, flags=flags, value=val)
        return None

    def close(self, *, unlink: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._shm.close()
        finally:
            if unlink or self._owner:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass


class ShmDoubleBufferSlot:
    """Double-buffered SharedMemory slot for large frame buffers."""

    def __init__(
        self,
        *,
        max_bytes: int = 1280 * 720 * 3,
        name: Optional[str] = None,
        create: bool = True,
    ) -> None:
        self.slot_bytes = max(4096, int(max_bytes))
        total_bytes = _FRAME_HDR_STRUCT.size + 2 * self.slot_bytes
        if create:
            if name is None:
                name = f"{DEFAULT_SHM_PREFIX}frm_{os.getpid()}_{time.monotonic_ns() & 0xFFFFFFFF:08x}"
            self._shm = SharedMemory(name=name, create=True, size=total_bytes)
            self._shm.buf[: _FRAME_HDR_STRUCT.size] = b"\x00" * _FRAME_HDR_STRUCT.size
            self._owner = True
        else:
            if not name:
                raise ValueError("ShmDoubleBufferSlot(create=False) requires name")
            self._shm = SharedMemory(name=name, create=False)
            self.slot_bytes = (self._shm.size - _FRAME_HDR_STRUCT.size) // 2
            self._owner = False
        self.name = self._shm.name
        self._write_seq = 0
        self._active_idx = 1
        self._closed = False

    def write_frame(self, frame: Any, frame_serial: int) -> bool:
        if self._closed or frame is None:
            return False
        import numpy as np

        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        if arr.ndim == 2:
            h, w = arr.shape
            c = 1
        elif arr.ndim == 3:
            h, w, c = arr.shape
        else:
            return False
        nbytes = int(arr.nbytes)
        if nbytes <= 0 or nbytes > self.slot_bytes:
            return False

        next_idx = 1 - self._active_idx
        offset = _FRAME_HDR_STRUCT.size + next_idx * self.slot_bytes
        buf = self._shm.buf
        odd_seq = self._write_seq + 1
        even_seq = self._write_seq + 2

        _SEQ_STRUCT.pack_into(buf, 0, odd_seq)
        buf[offset : offset + nbytes] = memoryview(arr).cast("B")
        _FRAME_HDR_STRUCT.pack_into(
            buf, 0, even_seq, int(frame_serial), self.slot_bytes, w, c, next_idx, h
        )
        self._active_idx = next_idx
        self._write_seq = even_seq
        return True

    def read_frame(self, seen_seq: int = 0) -> Optional[tuple[int, int, Any]]:
        """Return ``(seq, frame_serial, ndarray_copy)`` when a newer frame exists."""
        if self._closed:
            return None
        buf = self._shm.buf
        for _ in range(4):
            s1, frame_serial, slot_bytes, w, c, idx, h = _FRAME_HDR_STRUCT.unpack_from(buf, 0)
            if s1 == 0 or s1 == seen_seq:
                return None
            if s1 & 1:
                continue
            nbytes = int(w) * int(h) * int(c)
            if nbytes <= 0 or nbytes > slot_bytes or idx not in (0, 1):
                return None
            import numpy as np

            offset = _FRAME_HDR_STRUCT.size + idx * slot_bytes
            shape = (h, w) if c == 1 else (h, w, c)
            copy_arr = np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=offset).reshape(shape).copy()
            s2 = _SEQ_STRUCT.unpack_from(buf, 0)[0]
            if s1 == s2:
                return (s1, frame_serial, copy_arr)
        return None

    def close(self, *, unlink: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._shm.close()
        finally:
            if unlink or self._owner:
                try:
                    self._shm.unlink()
                except FileNotFoundError:
                    pass


def cleanup_stale_shm(prefix: str = DEFAULT_SHM_PREFIX) -> int:
    """Remove leftover ``/dev/shm/<prefix>*`` files from crashed runs (POSIX only)."""
    shm_dir = "/dev/shm"
    if not os.path.isdir(shm_dir):
        return 0
    removed = 0
    for entry in os.listdir(shm_dir):
        if entry.startswith(prefix):
            try:
                os.unlink(os.path.join(shm_dir, entry))
                removed += 1
            except OSError:
                pass
    return removed
