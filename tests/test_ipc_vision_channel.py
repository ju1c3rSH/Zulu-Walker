"""Tests for framework.ipc ShmResultSlot, ShmFrameSlot, and cleanup_stale_shm."""

from __future__ import annotations

import numpy as np

from framework.hal.interface.ai import Detection
from framework.ipc.vision_channel import (
    ShmFrameSlot,
    ShmResultSlot,
)


def test_shm_result_slot_roundtrip_and_seqlock() -> None:
    writer = ShmResultSlot(create=True)
    reader = ShmResultSlot(name=writer.name, create=False)
    try:
        assert reader.read(seen_seq=0) is None

        dets = (
            Detection(x=10, y=20, w=30, h=40, class_id=0, score=0.92),
            Detection(x=50, y=60, w=12, h=14, class_id=1, score=0.45),
        )
        seq = writer.write(
            viz_hb_ns=123456789,
            frame_serial=42,
            fps=58.5,
            ai_ok=True,
            success=True,
            reconnecting=False,
            fresh=True,
            error_code="",
            detections=dets,
            extra={"model": "yolo11n"},
        )
        assert seq == 2

        snap = reader.read(seen_seq=0)
        assert snap is not None
        assert snap.seq == 2
        assert snap.viz_hb_ns == 123456789
        assert snap.frame_serial == 42
        assert abs(snap.fps - 58.5) < 1e-4
        assert snap.ai_ok is True
        assert snap.success is True
        assert snap.fresh is True
        assert snap.error_code == ""
        assert len(snap.detections) == 2
        assert snap.detections[0].x == 10
        assert snap.detections[0].class_id == 0
        assert abs(snap.detections[0].score - 0.92) < 1e-5
        assert snap.extra == {"model": "yolo11n"}
        assert reader.read_heartbeat_ns() == 123456789

        # Same seq returns None (no new snapshot).
        assert reader.read(seen_seq=snap.seq) is None

        # Error snapshot clears detections cleanly.
        seq2 = writer.write(
            viz_hb_ns=223456789,
            frame_serial=43,
            fps=0.0,
            ai_ok=False,
            success=False,
            error_code="E_INFER_FAILED",
            detections=(),
        )
        snap2 = reader.read(seen_seq=snap.seq)
        assert snap2 is not None
        assert snap2.seq == seq2
        assert snap2.success is False
        assert snap2.error_code == "E_INFER_FAILED"
        assert snap2.detections == ()
    finally:
        reader.close()
        writer.close(unlink=True)


def test_shm_frame_slot_double_buffer_roundtrip() -> None:
    writer = ShmFrameSlot(max_bytes=64 * 64 * 3, create=True)
    reader = ShmFrameSlot(name=writer.name, create=False)
    try:
        assert reader.read_frame(seen_seq=0) is None

        img1 = np.full((16, 20, 3), 77, dtype=np.uint8)
        assert writer.write_frame(img1, frame_serial=7) is True
        out1 = reader.read_frame(seen_seq=0)
        assert out1 is not None
        seq1, fs1, arr1 = out1
        assert fs1 == 7
        assert arr1.shape == (16, 20, 3)
        assert int(arr1[0, 0, 0]) == 77
        assert reader.read_frame(seen_seq=seq1) is None

        img2 = np.full((16, 20, 3), 123, dtype=np.uint8)
        assert writer.write_frame(img2, frame_serial=8) is True
        out2 = reader.read_frame(seen_seq=seq1)
        assert out2 is not None
        _, fs2, arr2 = out2
        assert fs2 == 8
        assert int(arr2[5, 5, 2]) == 123
    finally:
        reader.close()
        writer.close(unlink=True)
