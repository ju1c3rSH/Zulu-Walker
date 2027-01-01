from __future__ import annotations

import logging
import maix.display
import maix.err
import maix.image
import numpy as np

logger = logging.getLogger(__name__)


class MaixCam2Display:
    def __init__(self) -> None:
        self._disp: maix.display.Display = maix.display.Display(
            open=True,
        )

    def show(self, frame) -> bool:
        if self._disp is None:
            return False
        try:
            if isinstance(frame, np.ndarray):
                frame = maix.image.cv2image(np.ascontiguousarray(frame), bgr=True, copy=False)
            err = self._disp.show(frame)
            return err == maix.err.Err.ERR_NONE
        except Exception as e:
            logger.warning("Display show failed: %s", e)
            return False

    def width(self) -> int:
        return self._disp.width() if self._disp else 0

    def height(self) -> int:
        return self._disp.height() if self._disp else 0

    def close(self) -> None:
        if self._disp is not None:
            try:
                self._disp.close()
            except Exception as e:
                logger.warning("Display close failed: %s", e)
            self._disp = None
