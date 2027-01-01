from __future__ import annotations

from typing import Any, Mapping, Optional

from apps.example_tracker.logic import compute_tracking_error
from framework.runtime.channels import SlotReader, SlotWriter
from framework.runtime.descriptor import DomainContext


class TrackerModule:
    def __init__(self) -> None:
        self._det_reader: Optional[SlotReader[Any]] = None
        self._cmd_writer: Optional[SlotWriter[Any]] = None
        self._seen_seq: int = 0
        self._frame_w: int = 640
        self._frame_h: int = 480

    def setup(self, ctx: DomainContext) -> None:
        cams = (ctx.config or {}).get("cameras") or []
        if cams:
            self._frame_w = int(cams[0].get("width", self._frame_w))
            self._frame_h = int(cams[0].get("height", self._frame_h))
        self._det_reader = (
            ctx.channels.slot_reader("det_results") if "det_results" in ctx.channels else None
        )
        self._cmd_writer = (
            ctx.channels.slot_writer("track_cmd") if "track_cmd" in ctx.channels else None
        )

    def start(self) -> None:
        pass

    def step(self) -> bool:
        if self._det_reader is None:
            return False
        snap = self._det_reader.read(self._seen_seq)
        if snap is None:
            return False
        self._seen_seq = snap.seq
        val = snap.value
        dets = (val.get("detections") if isinstance(val, Mapping) else getattr(val, "detections", ())) or ()
        err = compute_tracking_error(dets, self._frame_w, self._frame_h)
        if err is not None and self._cmd_writer is not None:
            self._cmd_writer.publish(err)
            return True
        return False

    def stop(self) -> None:
        self._det_reader = None
        self._cmd_writer = None
