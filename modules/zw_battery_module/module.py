from __future__ import annotations

from typing import Optional

from framework.hal.battery_sampler import BatterySampler
from framework.runtime.descriptor import DomainContext
from modules.zw_battery_module import get_sampler, init, loop


class BatteryModule:
    """RuntimeModule wrapper for battery polling."""

    def setup(self, ctx: DomainContext) -> None:
        init(ctx.machine, config=ctx.config)

    def start(self) -> None:
        pass

    def step(self) -> bool:
        loop()
        return False

    def stop(self) -> None:
        pass

    def get_sampler(self) -> Optional[BatterySampler]:
        return get_sampler()
