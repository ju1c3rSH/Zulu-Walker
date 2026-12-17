from __future__ import annotations

from typing import Optional

from framework.runtime.descriptor import DomainContext


class WifiStreamModule:
    """RuntimeModule wrapper for MaixCAM2 MJPEG Wi-Fi streaming."""

    def __init__(self) -> None:
        self._streamer: Optional[object] = None

    def setup(self, ctx: DomainContext) -> None:
        from modules.zw_wifi_stream.streamer import JpegStreamer

        self._streamer = JpegStreamer()

    def start(self) -> None:
        pass

    def step(self) -> bool:
        return False

    def stop(self) -> None:
        if self._streamer is not None:
            self._streamer.stop()
            self._streamer = None

    def get_streamer(self) -> Optional[object]:
        return self._streamer
