from __future__ import annotations

import logging
import time
from typing import Callable, Optional

from framework.runtime.channels import ChannelRegistry
from framework.runtime.descriptor import DomainContext, ModuleDescriptor, RuntimeModule
from framework.runtime.loader import filter_by_platform, instantiate_module
from framework.runtime.spec import DomainSpec

logger = logging.getLogger(__name__)


class DomainRunner:
    def __init__(
        self,
        domain_spec: DomainSpec,
        descriptors: list[ModuleDescriptor],
    ) -> None:
        self.spec = domain_spec
        self._descriptors = list(descriptors)
        self.modules: dict[str, RuntimeModule] = {}
        self._ordered: list[RuntimeModule] = []
        self._ordered_intervals: list[Optional[float]] = []
        self._last_step_at: list[float] = []
        self._started_modules: list[RuntimeModule] = []

    def setup(
        self,
        ctx: DomainContext,
        *,
        channel_resolver: Optional[Callable[[str], ChannelRegistry]] = None,
    ) -> None:
        platform_name = getattr(ctx.machine, "platform", None)
        active = filter_by_platform(self._descriptors, platform_name)
        for desc in active:
            mod = instantiate_module(desc)
            mod_ctx = (
                DomainContext(
                    domain_name=ctx.domain_name,
                    machine=ctx.machine,
                    event_bus=ctx.event_bus,
                    config=ctx.config,
                    runtime=ctx.runtime,
                    channels=channel_resolver(desc.name),
                    wdt_feed=ctx.wdt_feed,
                )
                if channel_resolver is not None
                else ctx
            )
            mod.setup(mod_ctx)
            self.modules[desc.name] = mod
            self._ordered.append(mod)
            self._ordered_intervals.append(desc.interval_s)
            self._last_step_at.append(-1.0)

    def start(self) -> None:
        try:
            for mod in self._ordered:
                mod.start()
                self._started_modules.append(mod)
        except BaseException:
            self.stop()
            raise

    def step_once(self, now: Optional[float] = None) -> bool:
        any_work = False
        ts = time.monotonic() if now is None else now
        for idx, mod in enumerate(self._ordered):
            interval = self._ordered_intervals[idx] if idx < len(self._ordered_intervals) else None
            if interval is not None:
                last = self._last_step_at[idx]
                if last >= 0.0 and (ts - last) < interval:
                    continue
                self._last_step_at[idx] = ts
            if mod.step():
                any_work = True
        return any_work

    def run_loop(
        self,
        *,
        should_stop: Callable[[], bool],
        on_tick: Optional[Callable[[], None]] = None,
        on_heartbeat: Optional[Callable[[bool], None]] = None,
        wdt_feed: Optional[Callable[[], None]] = None,
        idle_sleep_s: Optional[float] = None,
        fixed_sleep_s: Optional[float] = None,
        tick_hz: Optional[float] = None,
    ) -> None:
        hz = self.spec.tick_hz if tick_hz is None else tick_hz
        if hz is not None and hz <= 0.0:
            raise ValueError(f"tick_hz must be > 0, got {hz!r}")
        period = (1.0 / hz) if hz is not None else None
        sleep_idle = self.spec.tick_idle_s if idle_sleep_s is None else max(0.0, float(idle_sleep_s))
        next_tick = (time.monotonic() + period) if period is not None else 0.0
        while not should_stop():
            if wdt_feed is not None:
                wdt_feed()
            if on_tick is not None:
                on_tick()
            any_work = self.step_once()
            if on_heartbeat is not None:
                on_heartbeat(any_work)
            if period is not None:
                now = time.monotonic()
                remain = next_tick - now
                if remain > 0.0:
                    time.sleep(remain)
                    next_tick += period
                else:
                    next_tick = now + period
            elif fixed_sleep_s is not None:
                if fixed_sleep_s > 0.0:
                    time.sleep(fixed_sleep_s)
            else:
                time.sleep(0.0 if any_work else sleep_idle)

    def stop(self) -> None:
        if not self._started_modules and not self._ordered:
            return
        to_stop = list(self._ordered)
        self._started_modules.clear()
        self._ordered.clear()
        self._ordered_intervals.clear()
        self._last_step_at.clear()
        self.modules.clear()
        for mod in reversed(to_stop):
            try:
                mod.stop()
            except Exception:
                logger.exception("Module stop() failed")
