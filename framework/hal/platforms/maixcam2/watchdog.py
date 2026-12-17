"""MaixCAM2 hardware watchdog adapter (rate-limiting belongs to the caller)."""

from __future__ import annotations


class MaixWatchdog:
    """Adapter over ``maix.peripheral.wdt.WDT`` implementing Watchdog."""

    def __init__(self, timeout_s: float = 10.0) -> None:
        from maix.peripheral import wdt as _mwdt

        self._wdt = _mwdt.WDT(0, int(timeout_s * 1000))

    def feed(self) -> None:
        self._wdt.feed()

    def disable(self) -> None:
        self._wdt.stop()
