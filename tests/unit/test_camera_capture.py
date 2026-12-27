import numpy as np

from stanley.config import VisionSettings
from stanley.vision import capture


class FakeCapture:
    def __init__(self, index: int, backend: int) -> None:
        self.index = index
        self.backend = backend
        self.released = False

    def isOpened(self) -> bool:
        return self.index == 1 and self.backend == capture._BACKENDS[0][0]

    def set(self, *_args: object) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.isOpened():
            return True, np.zeros((480, 640, 3), dtype=np.uint8)
        return False, None

    def release(self) -> None:
        self.released = True


def test_camera_capture_keeps_index_zero_preferred_and_falls_back(monkeypatch):
    attempted: list[int] = []

    def open_fake(index: int, backend: int) -> FakeCapture:
        attempted.append(index)
        return FakeCapture(index, backend)

    monkeypatch.setattr(capture.cv2, "VideoCapture", open_fake)
    cam = capture.CameraCapture(VisionSettings(camera_index=0))

    assert cam.open()
    assert attempted[0] == 0
    assert cam.settings.camera_index == 0
    assert cam.active_index == 1
    assert cam.backend_name == capture._BACKENDS[0][1]
    assert (cam.actual_width, cam.actual_height) == (640, 480)

    cam.close()
    assert cam.active_index is None
