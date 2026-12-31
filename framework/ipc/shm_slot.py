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

_SLOT_HDR_STRUCT = struct.Struct("<QQQII")
_SEQ_STRUCT = struct.Struct("<Q")
_HB_STRUCT = struct.Struct("<QQ")
_SLOT_HDR_SIZE = _SLOT_HDR_STRUCT.size

_FRAME_HDR_STRUCT = struct.Struct("<QQIIBBB1xI")


@dataclass(frozen=True, slots=True)
class ShmSnapshot(Generic[T]):
    seq: int
    hb_ns: int
    flags: int
    value: T


class ShmSeqLockSlot(Generic[T]):
    def __init__(
        self,
        *,
        size: int = DEFAULT_SLOT_BYTES,
        codec: str | SlotCodec[T] = "json",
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
        self._last_nbytes = 0
        self._last_flags = 0
        self._closed = False

    def _require_open(self) -> memoryview:
        if self._closed:
            raise ValueError("ShmSeqLockSlot is closed")
        return self._shm.buf

    def write(
        self,
        value: T,
        *,
        hb_ns: Optional[int] = None,
        flags: int = 0,
    ) -> int:
        buf = self._require_open()
        prev_seq = self._write_seq
        prev_hb_seq = self._hb_seq
        prev_hb_ns = self._last_hb_ns
        odd_seq = prev_seq + 1
        even_seq = prev_seq + 2
        hb_val = prev_hb_ns if hb_ns is None else int(hb_ns)
        odd_hb = prev_hb_seq + 1
        even_hb = prev_hb_seq + 2

        _SLOT_HDR_STRUCT.pack_into(buf, 0, odd_seq, odd_hb, hb_val, 0, int(flags))
        try:
            payload_view = buf[_SLOT_HDR_SIZE : self.size]
            nbytes = self._codec.encode(value, payload_view)
            if nbytes < 0 or nbytes > self.capacity:
                raise BufferError(f"Encoded size {nbytes} out of range [0, {self.capacity}]")
        except BaseException:
            _SLOT_HDR_STRUCT.pack_into(
                buf, 0, prev_seq, prev_hb_seq, prev_hb_ns, self._last_nbytes, self._last_flags
            )
            raise

        _SLOT_HDR_STRUCT.pack_into(buf, 0, odd_seq, even_hb, hb_val, nbytes, int(flags))
        _SEQ_STRUCT.pack_into(buf, 0, even_seq)
        self._last_hb_ns = hb_val
        self._last_nbytes = nbytes
        self._last_flags = int(flags)
        self._hb_seq = even_hb
        self._write_seq = even_seq
        return even_seq

    def write_heartbeat(self, hb_ns: Optional[int] = None) -> None:
        buf = self._require_open()
        hb_val = time.monotonic_ns() if hb_ns is None else int(hb_ns)
        self._last_hb_ns = hb_val
        odd_hb = self._hb_seq + 1
        even_hb = self._hb_seq + 2
        _HB_STRUCT.pack_into(buf, 8, odd_hb, hb_val)
        _SEQ_STRUCT.pack_into(buf, 8, even_hb)
        self._hb_seq = even_hb

    def read_heartbeat_ns(self) -> int:
        buf = self._require_open()
        for _ in range(4):
            hb_s1, hb_ns = _HB_STRUCT.unpack_from(buf, 8)
            if hb_s1 & 1:
                continue
            hb_s2 = _SEQ_STRUCT.unpack_from(buf, 8)[0]
            if hb_s1 == hb_s2:
                return hb_ns
        return 0

    def read(self, seen_seq: int = 0) -> Optional[ShmSnapshot[T]]:
        buf = self._require_open()
        for _ in range(4):
            s1, hb_s1, hb_ns, nbytes, flags = _SLOT_HDR_STRUCT.unpack_from(buf, 0)
            if s1 == 0 or s1 == seen_seq:
                return None
            if (s1 & 1) or (hb_s1 & 1):
                continue
            if nbytes > self.capacity:
                s2 = _SEQ_STRUCT.unpack_from(buf, 0)[0]
                if s1 != s2:
                    continue
                raise ValueError(f"Corrupt slot header: payload_len={nbytes} > capacity={self.capacity}")
            raw_copy = bytes(buf[_SLOT_HDR_SIZE : _SLOT_HDR_SIZE + nbytes])
            s2 = _SEQ_STRUCT.unpack_from(buf, 0)[0]
            hb_s2 = _SEQ_STRUCT.unpack_from(buf, 8)[0]
            if s1 != s2 or hb_s1 != hb_s2:
                continue
            val = self._codec.decode(memoryview(raw_copy))
            return ShmSnapshot(seq=s1, hb_ns=hb_ns, flags=flags, value=val)
        return None

    def latest(self) -> Optional[ShmSnapshot[T]]:
        return self.read(seen_seq=0)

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

    def _require_open(self) -> memoryview:
        if self._closed:
            raise ValueError("ShmDoubleBufferSlot is closed")
        return self._shm.buf

    def write_frame(self, frame: Any, frame_serial: int, *, pixfmt: int = 0) -> int:
        buf = self._require_open()
        if frame is None:
            raise ValueError("Frame must not be None")
        fmt = int(pixfmt)
        if not (0 <= fmt <= 0xFF):
            raise ValueError(f"pixfmt must be in [0, 255], got {pixfmt!r}")
        import numpy as np

        arr = np.ascontiguousarray(frame, dtype=np.uint8)
        if arr.ndim == 2:
            h, w = arr.shape
            c = 1
        elif arr.ndim == 3:
            h, w, c = arr.shape
        else:
            raise ValueError(f"Expected 2D or 3D frame, got ndim={arr.ndim}")
        nbytes = int(arr.nbytes)
        if nbytes <= 0:
            raise ValueError("Frame must be non-empty")
        if nbytes > self.slot_bytes:
            raise BufferError(f"Frame size ({nbytes} B) exceeds slot capacity ({self.slot_bytes} B)")

        next_idx = 1 - self._active_idx
        offset = _FRAME_HDR_STRUCT.size + next_idx * self.slot_bytes
        prev_seq = self._write_seq
        odd_seq = prev_seq + 1
        even_seq = prev_seq + 2

        _SEQ_STRUCT.pack_into(buf, 0, odd_seq)
        try:
            buf[offset : offset + nbytes] = memoryview(arr).cast("B")
        except BaseException:
            _SEQ_STRUCT.pack_into(buf, 0, prev_seq)
            raise
        _FRAME_HDR_STRUCT.pack_into(
            buf,
            0,
            even_seq,
            int(frame_serial),
            self.slot_bytes,
            w,
            c,
            next_idx,
            fmt,
            h,
        )
        self._active_idx = next_idx
        self._write_seq = even_seq
        return even_seq

    def read_frame_with_fmt(self, seen_seq: int = 0) -> Optional[tuple[int, int, int, Any]]:
        buf = self._require_open()
        for _ in range(4):
            s1, frame_serial, slot_bytes, w, c, idx, pixfmt, h = _FRAME_HDR_STRUCT.unpack_from(buf, 0)
            if s1 == 0 or s1 == seen_seq:
                return None
            if s1 & 1:
                continue
            nbytes = int(w) * int(h) * int(c)
            if nbytes <= 0 or nbytes > slot_bytes or idx not in (0, 1):
                s2 = _SEQ_STRUCT.unpack_from(buf, 0)[0]
                if s1 != s2:
                    continue
                raise ValueError(
                    f"Corrupt frame header: shape=({h},{w},{c}) idx={idx} slot_bytes={slot_bytes}"
                )
            import numpy as np

            offset = _FRAME_HDR_STRUCT.size + idx * slot_bytes
            shape = (h, w) if c == 1 else (h, w, c)
            copy_arr = np.frombuffer(buf, dtype=np.uint8, count=nbytes, offset=offset).reshape(shape).copy()
            s2 = _SEQ_STRUCT.unpack_from(buf, 0)[0]
            if s1 == s2:
                return (s1, frame_serial, pixfmt, copy_arr)
        return None

    def read_frame(self, seen_seq: int = 0) -> Optional[tuple[int, int, Any]]:
        res = self.read_frame_with_fmt(seen_seq=seen_seq)
        if res is None:
            return None
        seq, frame_serial, _pixfmt, arr = res
        return (seq, frame_serial, arr)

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


def _extract_shm_pid(entry: str) -> Optional[int]:
    parts = entry.split("_")
    if len(parts) < 3:
        return None
    token = parts[-2]
    if not token.isdigit():
        return None
    pid = int(token)
    return pid if pid > 0 else None


def _is_pid_dead(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return False
    except ProcessLookupError:
        return True
    except PermissionError:
        return False


def cleanup_stale_shm(prefix: str = DEFAULT_SHM_PREFIX) -> int:
    shm_dir = "/dev/shm"
    if not os.path.isdir(shm_dir):
        return 0
    removed = 0
    for entry in os.listdir(shm_dir):
        if not entry.startswith(prefix):
            continue
        pid = _extract_shm_pid(entry)
        if pid is None or not _is_pid_dead(pid):
            continue
        try:
            os.unlink(os.path.join(shm_dir, entry))
            removed += 1
        except (FileNotFoundError, PermissionError):
            pass
    return removed
