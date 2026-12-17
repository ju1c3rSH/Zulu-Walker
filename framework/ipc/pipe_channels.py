from __future__ import annotations

import threading
from typing import Any, Callable, Iterable, Optional

from framework.cmd_queue import Cmd, CmdQueue


class PipeCmdSender:
    """Parent-side command pipe sender preserving ``CmdQueue.put(..., replace=...)`` semantics."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self._lock = threading.Lock()
        self._closed = False

    def send(self, cmd: Cmd, *, replace: bool = False) -> bool:
        if self._closed or self._conn is None:
            return False
        with self._lock:
            if self._closed:
                return False
            try:
                self._conn.send(("CMD", cmd.kind, cmd.payload, bool(replace)))
                return True
            except (BrokenPipeError, EOFError, OSError):
                return False

    def send_control(self, kind: str, payload: Any = None) -> bool:
        if self._closed or self._conn is None:
            return False
        with self._lock:
            if self._closed:
                return False
            try:
                self._conn.send(("CTL", kind, payload, False))
                return True
            except (BrokenPipeError, EOFError, OSError):
                return False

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
    """Worker-side command pipe reader draining into a local ``CmdQueue``."""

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


class PipeEventEmitter:
    """Worker-side event emitter forwarding whitelisted discrete events to core."""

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
                return False
        return self._send("EVT", event)

    def send_raw(self, kind: str, payload: Any = None) -> bool:
        return self._send(kind, payload)

    def _send(self, kind: str, payload: Any) -> bool:
        if self._conn is None:
            return False
        with self._lock:
            try:
                self._conn.send((kind, payload))
                return True
            except (BrokenPipeError, EOFError, OSError):
                return False

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except OSError:
                    pass
                self._conn = None


class PipeEventReceiver:
    """Core-side pipe reader dispatching discrete events into ``EventBus``."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn
        self.eof = False

    def drain(
        self,
        *,
        event_bus: Any = None,
        on_log: Optional[Callable[[Any], None]] = None,
        on_error: Optional[Callable[[Any], None]] = None,
    ) -> int:
        if self._conn is None or self.eof:
            return 0
        count = 0
        while True:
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
