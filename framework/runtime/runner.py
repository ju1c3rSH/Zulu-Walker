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

    def start(self) -> None:
        try:
            for mod in self._ordered:
                mod.start()
                self._started_modules.append(mod)
        except BaseException:
            self.stop()
            raise

    def step_once(self) -> bool:
        any_work = False
        for mod in self._ordered:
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
    ) -> None:
        sleep_idle = self.spec.tick_idle_s if idle_sleep_s is None else max(0.0, float(idle_sleep_s))
        while not should_stop():
            if wdt_feed is not None:
                wdt_feed()
            if on_tick is not None:
                on_tick()
            any_work = self.step_once()
            if on_heartbeat is not None:
                on_heartbeat(any_work)
            if fixed_sleep_s is not None:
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
        self.modules.clear()
        for mod in reversed(to_stop):
            try:
                mod.stop()
            except Exception:
                logger.exception("Module stop() failed")
