from __future__ import annotations

import multiprocessing
import os
from dataclasses import dataclass

import numpy as np
import pytest

from framework.cmd_queue import Cmd, CmdQueue
from framework.event_bus import EventBus
from framework.hal.interface.ai import Detection
from framework.ipc import (
    BytesSlotCodec,
    JsonSlotCodec,
    PipeCmdReceiver,
    PipeCmdSender,
    PipeEventEmitter,
    PipeEventReceiver,
    ShmDoubleBufferSlot,
    ShmSeqLockSlot,
    cleanup_stale_shm,
    resolve_slot_codec,
)
from modules.zw_opencv_module.ipc_codec import DetectionCodec, DetectionPayload


def test_resolve_slot_codec_is_strict() -> None:
    assert isinstance(resolve_slot_codec("json"), JsonSlotCodec)
    assert isinstance(resolve_slot_codec("bytes"), BytesSlotCodec)
    custom = JsonSlotCodec()
    assert resolve_slot_codec(custom) is custom

    for bad in ("auto", "", None, "pickle"):
        with pytest.raises(ValueError, match="Unknown slot codec"):
            resolve_slot_codec(bad)


def test_shm_seqlock_slot_json_latest_heartbeat_and_closed() -> None:
    writer = ShmSeqLockSlot(size=1024, codec=JsonSlotCodec(), create=True)
    reader = ShmSeqLockSlot(codec=JsonSlotCodec(), name=writer.name, create=False)
    try:
        assert reader.read(seen_seq=0) is None
        assert reader.latest() is None

        seq1 = writer.write({"ok": True, "count": 3}, hb_ns=1000, flags=5)
        snap = reader.read(seen_seq=0)
        assert snap is not None
        assert snap.seq == seq1
        assert snap.hb_ns == 1000
        assert snap.flags == 5
        assert snap.value == {"ok": True, "count": 3}

        latest = reader.latest()
        assert latest is not None
        assert latest.seq == seq1
        assert latest.value == {"ok": True, "count": 3}

        writer.write_heartbeat(hb_ns=2500)
        assert reader.read_heartbeat_ns() == 2500
        assert reader.read(seen_seq=seq1) is None
    finally:
        reader.close()
        writer.close(unlink=True)

    with pytest.raises(ValueError, match="closed"):
        writer.write({"x": 1})
    with pytest.raises(ValueError, match="closed"):
        writer.write_heartbeat(123)
    with pytest.raises(ValueError, match="closed"):
        reader.read()
    with pytest.raises(ValueError, match="closed"):
        reader.latest()
    with pytest.raises(ValueError, match="closed"):
        reader.read_heartbeat_ns()


def test_shm_seqlock_slot_bytes_and_detection_codec() -> None:
    b_writer = ShmSeqLockSlot(size=512, codec=BytesSlotCodec(), create=True)
    b_reader = ShmSeqLockSlot(codec=BytesSlotCodec(), name=b_writer.name, create=False)
    try:
        b_writer.write(b"\x01\x02\x03", hb_ns=42)
        snap = b_reader.read()
        assert snap is not None
        assert snap.value == b"\x01\x02\x03"
    finally:
        b_reader.close()
        b_writer.close(unlink=True)

    d_writer = ShmSeqLockSlot(size=4096, codec=DetectionCodec(), create=True)
    d_reader = ShmSeqLockSlot(codec=DetectionCodec(), name=d_writer.name, create=False)
    try:
        payload = DetectionPayload(
            frame_serial=9,
            fps=55.5,
            ai_ok=True,
            success=True,
            fresh=True,
            detections=(Detection(x=1, y=2, w=3, h=4, class_id=0, score=0.88),),
            extra={"line": {"offset": 12}},
        )
        d_writer.write(payload, hb_ns=777)
        snap = d_reader.read()
        assert snap is not None
        assert snap.hb_ns == 777
        assert snap.value.frame_serial == 9
        assert len(snap.value.detections) == 1
        assert snap.value.detections[0].x == 1
        assert snap.value.extra == {"line": {"offset": 12}}
    finally:
        d_reader.close()
        d_writer.close(unlink=True)


def test_shm_double_buffer_slot_pixfmt_and_fail_fast() -> None:
    writer = ShmDoubleBufferSlot(max_bytes=64 * 64 * 3, create=True)
    reader = ShmDoubleBufferSlot(name=writer.name, create=False)
    try:
        assert reader.read_frame(seen_seq=0) is None

        img1 = np.full((16, 20, 3), 77, dtype=np.uint8)
        seq1 = writer.write_frame(img1, frame_serial=7, pixfmt=1)
        assert seq1 > 0

        out = reader.read_frame_with_fmt(seen_seq=0)
        assert out is not None
        r_seq, serial, pixfmt, arr = out
        assert r_seq == seq1
        assert serial == 7
        assert pixfmt == 1
        assert arr.shape == (16, 20, 3)
        assert int(arr[0, 0, 0]) == 77
        assert reader.read_frame(seen_seq=seq1) is None

        with pytest.raises(ValueError, match="None"):
            writer.write_frame(None, frame_serial=8)
        with pytest.raises(ValueError, match="2D or 3D"):
            writer.write_frame(np.zeros((4,), dtype=np.uint8), frame_serial=8)
        with pytest.raises(ValueError, match="pixfmt"):
            writer.write_frame(img1, frame_serial=8, pixfmt=256)
        with pytest.raises(BufferError, match="exceeds slot capacity"):
            writer.write_frame(np.zeros((200, 200, 3), dtype=np.uint8), frame_serial=8)
    finally:
        reader.close()
        writer.close(unlink=True)

    with pytest.raises(ValueError, match="closed"):
        writer.write_frame(img1, frame_serial=9)
    with pytest.raises(ValueError, match="closed"):
        reader.read_frame()


def test_cleanup_stale_shm_only_removes_dead_pids() -> None:
    if not os.path.isdir("/dev/shm"):
        pytest.skip("POSIX /dev/shm not available")
    prefix = f"zwtest_{os.getpid()}_"
    live_name = f"{prefix}slot_{os.getpid()}_00000001"
    dead_name = f"{prefix}slot_99999999_00000002"
    live_path = os.path.join("/dev/shm", live_name)
    dead_path = os.path.join("/dev/shm", dead_name)
    with open(live_path, "wb") as f:
        f.write(b"\x00")
    with open(dead_path, "wb") as f:
        f.write(b"\x00")
    try:
        removed = cleanup_stale_shm(prefix=prefix)
        assert removed == 1
        assert os.path.exists(live_path)
        assert not os.path.exists(dead_path)
    finally:
        for p in (live_path, dead_path):
            if os.path.exists(p):
                os.unlink(p)


@dataclass(frozen=True)
class TargetFoundEvent:
    count: int


@dataclass(frozen=True)
class NoisyDebugEvent:
    x: int


def test_pipe_cmd_channel_and_event_bridge() -> None:
    ctx = multiprocessing.get_context("spawn")
    cmd_recv_conn, cmd_send_conn = ctx.Pipe(duplex=False)
    evt_recv_conn, evt_send_conn = ctx.Pipe(duplex=False)

    sender = PipeCmdSender(cmd_send_conn)
    receiver = PipeCmdReceiver(cmd_recv_conn)
    emitter = PipeEventEmitter(evt_send_conn, allowlist=(TargetFoundEvent,))
    evt_receiver = PipeEventReceiver(evt_recv_conn)

    try:
        q = CmdQueue(maxlen=16)
        assert sender.send(Cmd("SET_TARGET", {"color": "red"}), replace=True)
        assert sender.send(Cmd("SET_TARGET", {"color": "blue"}), replace=True)
        assert sender.send(Cmd("PING"))
        assert sender.send(Cmd("PING"))
        assert sender.send_control("SHUTDOWN")

        n = receiver.drain_into(q)
        assert n == 4
        drained = q.drain()
        assert len(drained) == 2
        assert drained[0] == Cmd("SET_TARGET", {"color": "blue"})
        assert drained[1] == Cmd("PING", {})
        assert receiver.control_messages == [("SHUTDOWN", None)]

        bus = EventBus()
        seen = []
        bus.subscribe(TargetFoundEvent, lambda e: seen.append(e.count))
        assert emitter.emit(TargetFoundEvent(count=2)) is True
        with pytest.raises(ValueError, match="not in allowlist"):
            emitter.emit(NoisyDebugEvent(x=1))

        for i in range(10):
            emitter.emit(TargetFoundEvent(count=10 + i))

        with pytest.raises(ValueError, match="max_msgs"):
            evt_receiver.drain(event_bus=bus, max_msgs=0)

        first_batch = evt_receiver.drain(event_bus=bus, max_msgs=4, max_time_ns=0)
        assert first_batch == 4
        assert len(seen) == 4

        rest = evt_receiver.drain(event_bus=bus, max_msgs=64, max_time_ns=0)
        assert rest == 7
        assert seen == [2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
    finally:
        sender.close()
        receiver.close()
        emitter.close()
        evt_receiver.close()

    with pytest.raises(ValueError, match="closed"):
        sender.send(Cmd("PING"))
    with pytest.raises(ValueError, match="closed"):
        emitter.emit(TargetFoundEvent(count=1))


def test_shm_seqlock_slot_write_error_does_not_poison_slot() -> None:
    writer = ShmSeqLockSlot(size=128, codec=JsonSlotCodec(), create=True)
    reader = ShmSeqLockSlot(codec=JsonSlotCodec(), name=writer.name, create=False)
    try:
        seq1 = writer.write({"ok": 1}, hb_ns=500)
        with pytest.raises(BufferError):
            writer.write({"huge": "x" * 200}, hb_ns=900)
        snap = reader.latest()
        assert snap is not None
        assert snap.seq == seq1
        assert snap.hb_ns == 500
        assert snap.value == {"ok": 1}
        assert reader.read_heartbeat_ns() == 500
    finally:
        reader.close()
        writer.close(unlink=True)


def test_pipe_event_heartbeat_dispatch() -> None:
    import multiprocessing

    recv_conn, send_conn = multiprocessing.Pipe(duplex=False)
    emitter = PipeEventEmitter(send_conn)
    receiver = PipeEventReceiver(recv_conn)
    heartbeats: list[int] = []
    try:
        emitter.send_raw("HB", 123456)
        emitter.send_raw("HB", 234567)
        drained = receiver.drain(on_heartbeat=heartbeats.append, max_time_ns=0)
        assert drained == 2
        assert heartbeats == [123456, 234567]
    finally:
        emitter.close()
        receiver.close()
