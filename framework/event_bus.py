import threading
import traceback
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple


class EventBus:
    def __init__(self, history_size: int = 1000, async_queue_size: int = 256):
        self._subscribers: Dict[type, List[Tuple[Callable, bool]]] = {}
        self._lock = threading.RLock()
        self._history: deque = deque(maxlen=history_size)

        self._async_cond = threading.Condition()
        self._async_queue: deque = deque(maxlen=max(1, int(async_queue_size)))
        self._async_thread: Optional[threading.Thread] = None
        self._async_pending = 0
        self._async_dropped = 0
        self._closed = False

    def subscribe(self, event_type: type, callback: Callable, *, async_: bool = False) -> None:
        with self._lock:
            subs = self._subscribers.setdefault(event_type, [])
            subs.append((callback, bool(async_)))

    def unsubscribe(self, event_type: type, callback: Callable) -> bool:
        with self._lock:
            subs = self._subscribers.get(event_type, [])
            for idx, (cb, _) in enumerate(subs):
                if cb == callback:
                    del subs[idx]
                    return True
            return False

    def publish(self, event: Any) -> None:
        with self._lock:
            self._history.append(event)
            subs = list(self._subscribers.get(type(event), ()))

        async_items: List[Tuple[Callable, Any]] = []
        for subscriber, is_async in subs:
            if is_async:
                async_items.append((subscriber, event))
            else:
                try:
                    subscriber(event)
                except Exception:
                    traceback.print_exc()

        if async_items:
            self._enqueue_async(async_items)

    def _enqueue_async(self, items: List[Tuple[Callable, Any]]) -> None:
        with self._async_cond:
            if self._closed:
                return
            maxlen = self._async_queue.maxlen
            for item in items:
                if len(self._async_queue) >= maxlen:
                    self._async_queue.popleft()
                    self._async_dropped += 1
                else:
                    self._async_pending += 1
                self._async_queue.append(item)
            if self._async_thread is None:
                self._async_thread = threading.Thread(
                    target=self._async_worker,
                    name="eventbus-async",
                    daemon=True,
                )
                self._async_thread.start()
            self._async_cond.notify()

    def _async_worker(self) -> None:
        while True:
            with self._async_cond:
                while not self._async_queue and not self._closed:
                    self._async_cond.wait()
                if self._closed and not self._async_queue:
                    return
                cb, event = self._async_queue.popleft()
            try:
                cb(event)
            except Exception:
                traceback.print_exc()
            finally:
                with self._async_cond:
                    self._async_pending = max(0, self._async_pending - 1)
                    if self._async_pending == 0:
                        self._async_cond.notify_all()

    @property
    def async_dropped(self) -> int:
        with self._async_cond:
            return self._async_dropped

    def wait_idle(self, timeout: float = 2.0) -> bool:
        """Wait until all queued async callbacks finish."""
        with self._async_cond:
            if self._async_pending == 0:
                return True
            return self._async_cond.wait_for(
                lambda: self._async_pending == 0,
                timeout=timeout,
            )

    def close(self, timeout: float = 2.0) -> None:
        with self._async_cond:
            self._closed = True
            self._async_cond.notify_all()
            thread = self._async_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    @property
    def history(self) -> List[Any]:
        with self._lock:
            return list(self._history)

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()
