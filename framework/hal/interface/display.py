from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np


@runtime_checkable
class Display(Protocol):
    def show(self, frame: np.ndarray) -> bool:
        ...

    def close(self) -> None:
        ...
