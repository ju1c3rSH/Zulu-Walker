from __future__ import annotations

import logging
import os
from typing import Iterable, Optional

logger = logging.getLogger(__name__)


def validate_cores(cores: Optional[Iterable[int]], *, label: str = "domain") -> tuple[int, ...]:
    """Normalize and validate CPU core IDs against ``os.cpu_count()``."""
    if cores is None:
        return ()
    result = tuple(int(c) for c in cores)
    if not result:
        return ()
    ncpu = os.cpu_count() or 0
    if ncpu > 0:
        invalid = [c for c in result if c < 0 or c >= ncpu]
        if invalid:
            raise ValueError(
                f"{label} cores {sorted(set(invalid))} exceed CPU count ({ncpu})"
            )
    return result


def bind_cores(cores: Optional[Iterable[int]], label: str = "process") -> None:
    """Bind current thread or process to explicit OS CPU core IDs."""
    if not cores:
        return
    target = {int(c) for c in cores}
    if not target:
        return
    try:
        os.sched_setaffinity(0, target)
        logger.debug("Bound '%s' to cores %s", label, sorted(target))
    except (AttributeError, OSError, PermissionError) as e:
        logger.debug("CPU affinity skipped for '%s' (%s): %s", label, sorted(target), e)
