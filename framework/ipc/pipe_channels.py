from __future__ import annotations

import threading
import time
from typing import Any, Callable, Iterable, Optional

from framework.cmd_queue import Cmd, CmdQueue


class PipeCmdSender:
    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self._lock = threading.Lock()
        self._closed = False

    def send(self, cmd: Cmd, *, replace: bool = False) -> bool:
        with self._lock:
            if self._closed or self._conn is None:
                raise ValueError("PipeCmdSender is closed")
            self._conn.send(("CMD", cmd.kind, cmd.payload, bool(replace)))
            return True

    def send_control(self, kind: str, payload: Any = None) -> bool:
        with self._lock:
            if self._closed or self._conn is None:
                raise ValueError("PipeCmdSender is closed")
            self._conn.send(("CTL", kind, payload, False))
            return True

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._conn is not None:
                try:
                    self._conn.close()
                except OSError:
                    pass
                self._conn = None


class PipeCmdReceiver:
    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self.eof = False
        self.control_messages: list[tuple[str, Any]] = []

    def drain_into(self, queue: CmdQueue) -> int:
        if self._conn is None or self.eof:
            return 0
        count = 0
        while True:
            try:
                if not self._conn.poll(0):
                    break
                msg = self._conn.recv()
            except (EOFError, BrokenPipeError, OSError):
                self.eof = True
                break
            tag, kind, payload, replace = msg
            if tag == "CTL":
                self.control_messages.append((kind, payload))
            elif tag == "CMD":
                queue.put(Cmd(kind=kind, payload=payload), replace=bool(replace))
                count += 1
        return count

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None


class MultiPipeCmdReceiver:
    def __init__(self, conns: Iterable[Any]) -> None:
        receivers = [
            c if isinstance(c, PipeCmdReceiver) else PipeCmdReceiver(c)
            for c in conns
        ]
        if not receivers:
            raise ValueError("MultiPipeCmdReceiver requires at least one connection")
        self._receivers = receivers

    @property
    def eof(self) -> bool:
        return all(r.eof for r in self._receivers)

    @property
    def control_messages(self) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for r in self._receivers:
            out.extend(r.control_messages)
        return out

    def drain_into(self, queue: CmdQueue) -> int:
        total = 0
        for r in self._receivers:
            total += r.drain_into(queue)
        return total

    def close(self) -> None:
        for r in self._receivers:
            r.close()


class PipeEventEmitter:
    def __init__(
        self,
        conn: Any,
        *,
        allowlist: Optional[Iterable[str | type]] = None,
    ) -> None:
        self._conn = conn
        if allowlist is None:
            self._allowlist = None
        else:
            self._allowlist = frozenset(
                item if isinstance(item, str) else item.__name__ for item in allowlist
            )
        self._lock = threading.Lock()

    def emit(self, event: Any) -> bool:
        if self._allowlist is not None:
            name = event if isinstance(event, str) else type(event).__name__
            if name not in self._allowlist:
                raise ValueError(f"Event {name!r} is not in allowlist")
        return self._send("EVT", event)

    def send_raw(self, kind: str, payload: Any = None) -> bool:
        return self._send(kind, payload)

    def _send(self, kind: str, payload: Any) -> bool:
        with self._lock:
            if self._conn is None:
                raise ValueError("PipeEventEmitter is closed")
            self._conn.send((kind, payload))
            return True

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except OSError:
                    pass
                self._conn = None


class PipeEventReceiver:
    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self.eof = False

    def drain(
        self,
        *,
        event_bus: Any = None,
        on_log: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[Any], None]] = None,
        on_heartbeat: Optional[Callable[[Any], None]] = None,
        max_msgs: int = 256,
        max_time_ns: int = 2_000_000,
    ) -> int:
        if max_msgs <= 0:
            raise ValueError("max_msgs must be > 0")
        if self._conn is None or self.eof:
            return 0
        count = 0
        deadline = time.monotonic_ns() + max_time_ns if max_time_ns > 0 else 0
        while count < max_msgs:
            if deadline and count > 0 and time.monotonic_ns() >= deadline:
                break
            try:
                if not self._conn.poll(0):
                    break
                kind, payload = self._conn.recv()
            except (EOFError, BrokenPipeError, OSError):
                self.eof = True
                break
            count += 1
            if kind == "EVT":
                if event_bus is not None:
                    event_bus.publish(payload)
            elif kind == "LOG" and callable(on_log):
                on_log(payload)
            elif kind == "ERROR" and callable(on_error):
                on_error(payload)
            elif kind == "HB" and callable(on_heartbeat):
                on_heartbeat(payload)
        return count

    def poll_once(self, timeout: float = 0.0) -> Optional[tuple[str, Any]]:
        if self._conn is None or self.eof:
            return None
        try:
            if not self._conn.poll(timeout):
                return None
            return self._conn.recv()
        except (EOFError, BrokenPipeError, OSError):
            self.eof = True
            return None

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
