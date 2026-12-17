from __future__ import annotations

from framework.runtime.descriptor import DomainContext
from modules.zw_uart_module import get_interface, init, start, stop


class UartModule:
    """RuntimeModule wrapper for STM32 UART communication."""

    def setup(self, ctx: DomainContext) -> None:
        init(ctx.machine, event_bus=ctx.event_bus, config=ctx.config)

    def start(self) -> None:
        start()

    def step(self) -> bool:
        return False

    def stop(self) -> None:
        stop()

    def get_interface(self):
        return get_interface()
