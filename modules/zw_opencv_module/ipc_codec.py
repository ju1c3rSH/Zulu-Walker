from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from framework.hal.interface.ai import Detection

_HDR_STRUCT = struct.Struct("<QIfHBB")  # frame_serial, reserved/extra, fps, n_det, flags, err_len
_DET_STRUCT = struct.Struct("<iiiiif")  # x, y, w, h, class_id, score
_EXTRA_HDR_STRUCT = struct.Struct("<H")

FLAG_AI_OK = 1 << 0
FLAG_SUCCESS = 1 << 1
FLAG_RECONNECTING = 1 << 2
FLAG_FRESH = 1 << 3

_ERR_MAX_LEN = 64
MAX_DETS = 128


@dataclass(frozen=True, slots=True)
class DetectionPayload:
    """Compact perception snapshot carried across ``ShmSeqLockSlot``."""

    frame_serial: int = 0
    fps: float = 0.0
    ai_ok: bool = False
    success: bool = True
    reconnecting: bool = False
    fresh: bool = False
    error_code: str = ""
    detections: tuple[Detection, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


class DetectionCodec:
    """Binary ``SlotCodec`` for ``DetectionPayload`` inside a 4 KB ``ShmSeqLockSlot``."""

    def encode(self, value: DetectionPayload | Mapping[str, Any], dst: memoryview) -> int:
        if isinstance(value, Mapping):
            payload = DetectionPayload(
                frame_serial=int(value.get("frame_serial", 0)),
                fps=float(value.get("fps", 0.0)),
                ai_ok=bool(value.get("ai_ok", False)),
                success=bool(value.get("success", True)),
                reconnecting=bool(value.get("reconnecting", False)),
                fresh=bool(value.get("fresh", False)),
                error_code=str(value.get("error_code", "") or ""),
                detections=tuple(value.get("detections", ()) or ()),
                extra=dict(value.get("extra") or {}),
            )
        else:
            payload = value

        err_bytes = payload.error_code.encode("utf-8", errors="ignore")[: _ERR_MAX_LEN - 1]
        flags = (
            (FLAG_AI_OK if payload.ai_ok else 0)
            | (FLAG_SUCCESS if payload.success else 0)
            | (FLAG_RECONNECTING if payload.reconnecting else 0)
            | (FLAG_FRESH if payload.fresh else 0)
        )
        dets: Sequence[Detection] = tuple(payload.detections)[:MAX_DETS]
        n_det = len(dets)

        extra_bytes = b""
        if payload.extra:
            extra_bytes = json.dumps(
                payload.extra, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")

        header_end = _HDR_STRUCT.size + len(err_bytes)
        dets_end = header_end + n_det * _DET_STRUCT.size
        total = dets_end + _EXTRA_HDR_STRUCT.size + len(extra_bytes)
        if total > len(dst):
            extra_bytes = b""
            total = dets_end + _EXTRA_HDR_STRUCT.size
            if total > len(dst):
                raise BufferError(
                    f"DetectionPayload ({total} B) exceeds slot capacity ({len(dst)} B)"
                )

        _HDR_STRUCT.pack_into(
            dst,
            0,
            int(payload.frame_serial),
            0,
            float(payload.fps),
            n_det,
            flags,
            len(err_bytes),
        )
        if err_bytes:
            dst[_HDR_STRUCT.size : header_end] = err_bytes

        for idx, det in enumerate(dets):
            _DET_STRUCT.pack_into(
                dst,
                header_end + idx * _DET_STRUCT.size,
                int(det.x),
                int(det.y),
                int(det.w),
                int(det.h),
                int(det.class_id),
                float(det.score),
            )

        _EXTRA_HDR_STRUCT.pack_into(dst, dets_end, len(extra_bytes))
        if extra_bytes:
            extra_start = dets_end + _EXTRA_HDR_STRUCT.size
            dst[extra_start : extra_start + len(extra_bytes)] = extra_bytes
        return total

    def decode(self, src: memoryview) -> DetectionPayload:
        if len(src) < _HDR_STRUCT.size:
            return DetectionPayload()
        frame_serial, _res, fps, n_det, flags, err_len = _HDR_STRUCT.unpack_from(src, 0)
        err_len = min(err_len, _ERR_MAX_LEN - 1)
        header_end = _HDR_STRUCT.size + err_len
        error_code = bytes(src[_HDR_STRUCT.size : header_end]).decode("utf-8", errors="replace")

        det_count = min(n_det, MAX_DETS)
        dets_end = header_end + det_count * _DET_STRUCT.size
        dets = tuple(
            Detection(x=x, y=y, w=w, h=h, class_id=cid, score=score)
            for x, y, w, h, cid, score in (
                _DET_STRUCT.unpack_from(src, header_end + i * _DET_STRUCT.size)
                for i in range(det_count)
            )
        )

        extra: dict[str, Any] = {}
        if len(src) >= dets_end + _EXTRA_HDR_STRUCT.size:
            extra_len = _EXTRA_HDR_STRUCT.unpack_from(src, dets_end)[0]
            extra_start = dets_end + _EXTRA_HDR_STRUCT.size
            if 0 < extra_len <= len(src) - extra_start:
                try:
                    extra = json.loads(
                        bytes(src[extra_start : extra_start + extra_len]).decode("utf-8")
                    )
                except ValueError:
                    extra = {}

        return DetectionPayload(
            frame_serial=frame_serial,
            fps=fps,
            ai_ok=bool(flags & FLAG_AI_OK),
            success=bool(flags & FLAG_SUCCESS),
            reconnecting=bool(flags & FLAG_RECONNECTING),
            fresh=bool(flags & FLAG_FRESH),
            error_code=error_code,
            detections=dets,
            extra=extra,
        )
