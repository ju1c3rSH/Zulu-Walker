"""Compatibility wrapper over generic ``ShmSeqLockSlot`` + ``DetectionCodec``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from framework.hal.interface.ai import Detection
from framework.ipc.shm_slot import (
    DEFAULT_SHM_PREFIX,
    DEFAULT_SLOT_BYTES,
    ShmDoubleBufferSlot,
    ShmSeqLockSlot,
    cleanup_stale_shm,
)
from modules.zw_opencv_module.ipc_codec import (
    FLAG_AI_OK,
    FLAG_FRESH,
    FLAG_RECONNECTING,
    FLAG_SUCCESS,
    MAX_DETS,
    DetectionCodec,
    DetectionPayload,
)

RESULT_SHM_BYTES = DEFAULT_SLOT_BYTES
ShmFrameSlot = ShmDoubleBufferSlot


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
    """Backward-compatible facade backed by ``ShmSeqLockSlot`` + ``DetectionCodec``."""

    def __init__(self, *, name: Optional[str] = None, create: bool = True) -> None:
        self._slot: ShmSeqLockSlot[DetectionPayload] = ShmSeqLockSlot(
            size=RESULT_SHM_BYTES,
            codec=DetectionCodec(),
            name=name,
            create=create,
        )
        self.name = self._slot.name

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
        payload = DetectionPayload(
            frame_serial=frame_serial,
            fps=fps,
            ai_ok=ai_ok,
            success=success,
            reconnecting=reconnecting,
            fresh=fresh,
            error_code=error_code,
            detections=tuple(detections),
            extra=dict(extra or {}),
        )
        return self._slot.write(payload, hb_ns=viz_hb_ns)

    def read_heartbeat_ns(self) -> int:
        return self._slot.read_heartbeat_ns()

    def read(self, seen_seq: int = 0) -> Optional[ShmResultSnapshot]:
        snap = self._slot.read(seen_seq=seen_seq)
        if snap is None:
            return None
        val = snap.value
        return ShmResultSnapshot(
            seq=snap.seq,
            viz_hb_ns=snap.hb_ns,
            frame_serial=val.frame_serial,
            fps=val.fps,
            ai_ok=val.ai_ok,
            success=val.success,
            reconnecting=val.reconnecting,
            fresh=val.fresh,
            error_code=val.error_code,
            detections=val.detections,
            extra=val.extra,
        )

    def close(self, *, unlink: bool = False) -> None:
        self._slot.close(unlink=unlink)


__all__ = [
    "DEFAULT_SHM_PREFIX",
    "FLAG_AI_OK",
    "FLAG_FRESH",
    "FLAG_RECONNECTING",
    "FLAG_SUCCESS",
    "MAX_DETS",
    "RESULT_SHM_BYTES",
    "ShmFrameSlot",
    "ShmResultSnapshot",
    "ShmResultSlot",
    "cleanup_stale_shm",
]
