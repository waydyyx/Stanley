"""Capture caméra via OpenCV (DirectShow en priorité sous Windows).

Aucune image n'est écrite sur disque : seules les frames en mémoire sont
traitées, puis oubliées.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..config import VisionSettings

_BACKENDS: list[tuple[int, str]] = []
for _name in ("CAP_DSHOW", "CAP_MSMF", "CAP_ANY"):
    _val = getattr(cv2, _name, None)
    if _val is not None:
        _BACKENDS.append((int(_val), _name.replace("CAP_", "")))

_CAMERA_INDEX_SCAN = range(4)


class CameraCapture:
    def __init__(self, settings: VisionSettings) -> None:
        self.settings = settings
        self._cap: cv2.VideoCapture | None = None
        self.backend_name: str = "-"
        self.active_index: int | None = None
        self.actual_width: int = 0
        self.actual_height: int = 0

    def open(self) -> bool:
        preferred = self.settings.camera_index
        indices = [preferred, *(index for index in _CAMERA_INDEX_SCAN if index != preferred)]
        for idx in indices:
            for backend, name in _BACKENDS:
                cap = cv2.VideoCapture(idx, backend)
                if not cap.isOpened():
                    cap.release()
                    continue
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.settings.width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.settings.height)
                cap.set(cv2.CAP_PROP_FPS, self.settings.target_fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    self._cap = cap
                    self.backend_name = name
                    self.active_index = idx
                    self.actual_height, self.actual_width = frame.shape[:2]
                    return True
                cap.release()
        return False

    @property
    def video(self) -> cv2.VideoCapture | None:
        """Capture OpenCV brute, à utiliser uniquement par le thread vision."""
        return self._cap

    def read(self) -> np.ndarray | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return frame

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self.active_index = None

    def __enter__(self) -> "CameraCapture":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
