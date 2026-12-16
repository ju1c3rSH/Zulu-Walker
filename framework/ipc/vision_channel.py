"""Minimal IPC primitives for dual-process (Control / Vision) isolation."""

from __future__ import annotations

import json
import os
import struct
import time
from dataclasses import dataclass
from multiprocessing.shared_memory import SharedMemory
from typing import Any, Optional, Sequence

from framework.hal.interface.ai import Detection

DEFAULT_SHM_PREFIX = "zw_"
RESULT_SHM_BYTES = 4096

_HDR_STRUCT = struct.Struct("<QQQfHBB")  # seq, viz_hb_ns, frame_serial, fps, n_det, flags, err_len (32 B)
_SEQ_STRUCT = struct.Struct("<Q")
_DET_STRUCT = struct.Struct("<iiiiif")  # x, y, w, h, class_id, score (24 B)
_EXTRA_HDR_STRUCT = struct.Struct("<H")

_ERR_OFFSET = _HDR_STRUCT.size  # 32
_ERR_MAX_LEN = 64
_DET_OFFSET = _ERR_OFFSET + _ERR_MAX_LEN  # 96
MAX_DETS = 128
_EXTRA_OFFSET = _DET_OFFSET + MAX_DETS * _DET_STRUCT.size  # 3168
_EXTRA_MAX_LEN = RESULT_SHM_BYTES - _EXTRA_OFFSET - _EXTRA_HDR_STRUCT.size  # 926

FLAG_AI_OK = 1 << 0
FLAG_SUCCESS = 1 << 1
FLAG_RECONNECTING = 1 << 2
FLAG_FRESH = 1 << 3

_FRAME_HDR_STRUCT = struct.Struct("<QQIIBB2xI")  # seq, frame_serial, slot_bytes, width, channels, active_idx, height (32 B)


@dataclass(frozen=True, slots=True)
class ShmResultSnapshot:
    seq: int
    viz_hb_ns: int
    frame_serial: int
    fps: float
    ai_ok: bool
    success: bool
    reconnecting: bool
    fresh: bool
    error_code: str
    detections: tuple[Detection, ...]
    extra: dict[str, Any]


class ShmResultSlot:
    """Single-page (4 KB) lock-free SeqLock SharedMemory slot for vision results & heartbeat."""

    def __init__(self, *, name: Optional[str] = None, create: bool = True) -> None:
        if create:
            if name is None:
                name = f"{DEFAULT_SHM_PREFIX}res_{os.getpid()}_{time.monotonic_ns() & 0xFFFFFFFF:08x}"
            self._shm = SharedMemory(name=name, create=True, size=RESULT_SHM_BYTES)
            self._shm.buf[:RESULT_SHM_BYTES] = b"\x00" * RESULT_SHM_BYTES
            self._owner = True
        else:
            if not name:
                raise ValueError("ShmResultSlot(create=False) requires name")
            self._shm = SharedMemory(name=name, create=False)
            self._owner = False
        self.name = self._shm.name
        self._write_seq = 0
        self._closed = False

    def write(
        self,
        *,
        viz_hb_ns: int,
        frame_serial: int,
        fps: float,
        ai_ok: bool,
        success: bool,
        reconnecting: bool = False,
        fresh: bool = False,
        error_code: str = "",
        detections: Sequence[Detection] = (),
        extra: Optional[dict[str, Any]] = None,
    ) -> int:
        if self._closed:
            return self._write_seq
        buf = self._shm.buf
        odd_seq = self._write_seq + 1
        even_seq = self._write_seq + 2

        err_bytes = error_code.encode("utf-8", errors="ignore")[: _ERR_MAX_LEN - 1]
        flags = (
            (FLAG_AI_OK if ai_ok else 0)
            | (FLAG_SUCCESS if success else 0)
            | (FLAG_RECONNECTING if reconnecting else 0)
            | (FLAG_FRESH if fresh else 0)
        )
        dets = tuple(detections)[:MAX_DETS]
        n_det = len(dets)

        extra_bytes = b""
        if extra:
            extra_bytes = json.dumps(extra, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            if len(extra_bytes) > _EXTRA_MAX_LEN:
                extra_bytes = b""

        _SEQ_STRUCT.pack_into(buf, 0, odd_seq)
        _HDR_STRUCT.pack_into(
            buf,
            0,
            odd_seq,
            int(viz_hb_ns),
            int(frame_serial),
            float(fps),
            n_det,
            flags,
            len(err_bytes),
        )
        if err_bytes:
            buf[_ERR_OFFSET : _ERR_OFFSET + len(err_bytes)] = err_bytes
        for idx, det in enumerate(dets):
            _DET_STRUCT.pack_into(
                buf,
                _DET_OFFSET + idx * _DET_STRUCT.size,
                int(det.x),
                int(det.y),
                int(det.w),
                int(det.h),
                int(det.class_id),
                float(det.score),
            )
        _EXTRA_HDR_STRUCT.pack_into(buf, _EXTRA_OFFSET, len(extra_bytes))
        if extra_bytes:
            start = _EXTRA_OFFSET + _EXTRA_HDR_STRUCT.size
            buf[start : start + len(extra_bytes)] = extra_bytes

        _SEQ_STRUCT.pack_into(buf, 0, even_seq)
        self._write_seq = even_seq
        return even_seq

    def read_heartbeat_ns(self) -> int:
        """Fast read of (seq, viz_hb_ns) without unpacking detections."""
        if self._closed:
            return 0
        buf = self._shm.buf
        for _ in range(4):
            s1, hb_ns, _, _, _, _, _ = _HDR_STRUCT.unpack_from(buf, 0)
            if s1 & 1:
                continue
            s2 = _SEQ_STRUCT.unpack_from(buf, 0)[0]
            if s1 == s2:
                return hb_ns
        return 0

    def read(self, seen_seq: int = 0) -> Optional[ShmResultSnapshot]:
        """Return newest snapshot if seq > 0 and differs from ``seen_seq``."""
        if self._closed:
            return None
        buf = self._shm.buf
        for _ in range(4):
            s1, hb_ns, frame_serial, fps, n_det, flags, err_len = _HDR_STRUCT.unpack_from(buf, 0)
            if s1 == 0 or s1 == seen_seq:
                return None
            if s1 & 1:
                continue
            err_raw = bytes(buf[_ERR_OFFSET : _ERR_OFFSET + min(err_len, _ERR_MAX_LEN - 1)])
            det_count = min(n_det, MAX_DETS)
            det_end = _DET_OFFSET + det_count * _DET_STRUCT.size
            det_raw = bytes(buf[_DET_OFFSET:det_end]) if det_count else b""
            extra_len = _EXTRA_HDR_STRUCT.unpack_from(buf, _EXTRA_OFFSET)[0]
            extra_raw = b""
            if 0 < extra_len <= _EXTRA_MAX_LEN:
                start = _EXTRA_OFFSET + _EXTRA_HDR_STRUCT.size
                extra_raw = bytes(buf[start : start + extra_len])
            s2 = _SEQ_STRUCT.unpack_from(buf, 0)[0]
            if s1 != s2:
                continue

            dets = tuple(
                Detection(x=x, y=y, w=w, h=h, class_id=cid, score=score)
                for x, y, w, h, cid, score in (
                    _DET_STRUCT.unpack_from(det_raw, i * _DET_STRUCT.size)
                    for i in range(det_count)
                )
            )
            extra: dict[str, Any] = {}
            if extra_raw:
                try:
                    extra = json.loads(extra_raw.decode("utf-8"))
                except ValueError:
                    extra = {}
            return ShmResultSnapshot(
                seq=s1,
                viz_hb_ns=hb_ns,
                frame_serial=frame_serial,
                fps=fps,
                ai_ok=bool(flags & FLAG_AI_OK),
                success=bool(flags & FLAG_SUCCESS),
                reconnecting=bool(flags & FLAG_RECONNECTING),
                fresh=bool(flags & FLAG_FRESH),
                error_code=err_raw.decode("utf-8", errors="replace"),
                detections=dets,
                extra=extra,
            )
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


class ShmFrameSlot:
    """Double-buffered SharedMemory slot for desktop preview frames only."""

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
                raise ValueError("ShmFrameSlot(create=False) requires name")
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
