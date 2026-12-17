# -*- coding: utf-8 -*-
"""Processor registry and opt-in activation (``enable_optional``)."""
from __future__ import annotations

import importlib

from .base import Processor, VisionResult, ColorTrackable
from .ai_inference_processor import AIInferenceProcessor

OPTIONAL_PROCESSORS = {
    "LineFollowProcessor": ".line_follow_processor",
}


def enable_optional(names) -> None:
    """Import and register the named opt-in processors; repeated calls are safe.

    Raises:
        KeyError: An unknown name fails at startup instead of silently
            leaving a task unregistered.
    """
    for name in names:
        importlib.import_module(OPTIONAL_PROCESSORS[name], __package__)


__all__ = [
    "Processor", "VisionResult", "ColorTrackable",
    "AIInferenceProcessor",
    "OPTIONAL_PROCESSORS", "enable_optional",
]
