"""Tests for generic IPC primitives (ShmSeqLockSlot, SlotCodec, PipeCmdChannel, PipeEventBridge)."""

from __future__ import annotations

import multiprocessing
from dataclasses import dataclass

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
    ShmSeqLockSlot,
)
from modules.zw_opencv_module.ipc_codec import DetectionCodec, DetectionPayload


def test_shm_seqlock_slot_json_and_heartbeat_separation() -> None:
    writer = ShmSeqLockSlot(size=1024, codec=JsonSlotCodec(), create=True)
    reader = ShmSeqLockSlot(codec=JsonSlotCodec(), name=writer.name, create=False)
    try:
        assert reader.read(seen_seq=0) is None

        seq1 = writer.write({"ok": True, "count": 3}, hb_ns=1000, flags=5)
        snap = reader.read(seen_seq=0)
        assert snap is not None
        assert snap.seq == seq1
        assert snap.hb_ns == 1000
        assert snap.flags == 5
        assert snap.value == {"ok": True, "count": 3}

        # Heartbeat-only update advances hb_ns without changing payload seq.
        writer.write_heartbeat(hb_ns=2500)
        assert reader.read_heartbeat_ns() == 2500
        assert reader.read(seen_seq=seq1) is None
    finally:
        reader.close()
        writer.close(unlink=True)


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
        assert emitter.emit(NoisyDebugEvent(x=1)) is False

        evt_receiver.drain(event_bus=bus)
        assert seen == [2]
    finally:
        sender.close()
        receiver.close()
        emitter.close()
        evt_receiver.close()
