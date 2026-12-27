"""Tests avec caméra simulée : pipeline (points de main) et activation des modes."""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from stanley.bus import EventBus
from stanley.config import GestureSettings, Settings, VisionSettings
from stanley.vision.camera_ptz import UvcCameraController
from stanley.vision.faces import FaceDetection
from stanley.vision.landmarks import HandObservation
from stanley.vision.pipeline import VisionPipeline
from stanley.vision.vlm import VisionActive

# Main droite ouverte synthétique (mêmes points que tests/unit/test_features.py)
_OPEN: dict[int, tuple[float, float]] = {
    0: (0.00, 0.00),
    1: (-0.25, 0.15), 2: (-0.45, 0.35), 3: (-0.60, 0.50), 4: (-0.75, 0.62),
    5: (-0.30, 0.90), 6: (-0.32, 1.25), 7: (-0.33, 1.45), 8: (-0.34, 1.65),
    9: (0.00, 1.00), 10: (0.00, 1.35), 11: (0.00, 1.55), 12: (0.00, 1.75),
    13: (0.22, 0.92), 14: (0.24, 1.25), 15: (0.25, 1.43), 16: (0.26, 1.60),
    17: (0.40, 0.82), 18: (0.45, 1.05), 19: (0.47, 1.18), 20: (0.49, 1.30),
}


def _open_landmarks(scale: float = 0.2) -> np.ndarray:
    pts = np.zeros((21, 3), dtype=float)
    for i, (x, y) in _OPEN.items():
        pts[i, 0] = 0.5 + x * scale
        pts[i, 1] = 0.85 - y * scale
    return pts


class FakeVideo:
    def __init__(self) -> None:
        self.calls: list[tuple[int, float]] = []

    def set(self, prop: int, value: float) -> bool:
        self.calls.append((int(prop), float(value)))
        return True


class FakeCapture:
    def __init__(self, settings) -> None:
        self.backend_name = "SIMU"
        self.active_index = settings.camera_index
        self.actual_width = 64
        self.actual_height = 48
        self.video = FakeVideo()
        self.closed = False
        self._frame = np.zeros((48, 64, 3), dtype=np.uint8)

    def open(self) -> bool:
        return True

    def read(self) -> np.ndarray:
        return self._frame

    def close(self) -> None:
        self.closed = True


class FakeLandmarker:
    def __init__(self) -> None:
        self.closed = False
        self.calls = 0

    def detect_all(self, frame: np.ndarray, timestamp_ms: int) -> list[HandObservation]:
        self.calls += 1
        return [HandObservation(landmarks=_open_landmarks(), label="Left", score=0.98)]

    def close(self) -> None:
        self.closed = True


class FakeFaceDetector:
    def __init__(self, face: FaceDetection | None) -> None:
        self.face = face
        self.calls = 0

    def detect_largest(self, frame: np.ndarray, timestamp_ms: int) -> FaceDetection | None:
        self.calls += 1
        return self.face


def test_pipeline_main_simulee_et_camera_simulee():
    settings = Settings(
        vision=VisionSettings(camera_index=0, preview_enabled=False, width=64, height=48),
        gestures=GestureSettings(window_frames=3, open_confirm_ms=1),
    )
    bus = EventBus()
    logger = logging.getLogger("stanley.test.vision")
    controller = UvcCameraController()
    controller.move_pan(10.0)  # ordre en attente → doit être exécuté par le thread vision

    cap = FakeCapture(settings.vision)
    landmarker = FakeLandmarker()
    pipeline = VisionPipeline(
        lambda: settings,
        bus,
        logger,
        camera_controller=controller,
        capture_factory=lambda vs: cap,
        landmarker_factory=lambda vs: landmarker,
    )
    pipeline.start()
    try:
        deadline = time.time() + 2.0
        found = False
        while time.time() < deadline:
            if any(
                ev.get("type") == "gesture_event" and ev.get("event") == "OPEN_PALM_START"
                for ev in bus.recent(200)
            ):
                found = True
                break
            time.sleep(0.02)
        assert found, "Le geste OPEN_PALM_START n'a pas été publié"
        assert pipeline.get_latest_frame() is not None
        # L'ordre PTZ a été envoyé sur la capture ouverte, uniquement via le thread vision
        assert (int(cv2.CAP_PROP_PAN), 10.0) in cap.video.calls
        assert (int(cv2.CAP_PROP_TILT), 0.0) in cap.video.calls
        assert landmarker.calls > 0
    finally:
        pipeline.stop()

    assert cap.closed is True
    assert landmarker.closed is True
    assert pipeline.get_latest_frame() is None


def test_choisir_mode_suivi_active_vraiment_meme_si_enabled_false():
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    cam = UvcCameraController()
    detector = FakeFaceDetector(FaceDetection(cx=0.80, cy=0.50, width=0.2, height=0.2))
    va = VisionActive(
        logger=logging.getLogger("stanley.test.vlm"),
        camera_controller=cam,
        frame_provider=lambda: frame,
        face_detector=detector,
    )
    assert va.enabled is False
    assert va.mode == "off"

    va.set_mode("follow")
    try:
        assert va.mode == "follow"
        assert cam.mode == "follow"
        assert va.running is True
        deadline = time.time() + 1.0
        while time.time() < deadline and cam.position.pan >= 0:
            time.sleep(0.02)
        # Visage à droite → pan négatif (caméra tourne à droite)
        assert cam.position.pan < 0.0
        assert detector.calls > 0
    finally:
        va.set_mode("off")
        va.stop()

    assert cam.mode == "off"
    assert va.mode == "off"
    assert va.running is False


def test_mode_autonome_sans_balayage_fixe_ne_bouge_pas_seul(monkeypatch):
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    cam = UvcCameraController()
    va = VisionActive(
        logger=logging.getLogger("stanley.test.vlm.auto"),
        camera_controller=cam,
        frame_provider=lambda: frame,
        face_detector=FakeFaceDetector(None),
    )
    monkeypatch.setattr(va, "_describe", lambda jpeg, prompt="": "description simulée")
    va.set_mode("autonomous")
    try:
        assert va.running is True
        assert cam.mode == "autonomous"
        # Plus de balayage fixe : le mode seul ne bouge pas la caméra ;
        # l'exploration est décidée par l'agent (ProactiveController).
        time.sleep(0.4)
        assert cam.position.pan == 0.0
        assert cam.position.tilt == 0.0
        # L'analyse de la vue courante continue néanmoins.
        deadline = time.time() + 1.0
        while time.time() < deadline and not va.get_last_description():
            time.sleep(0.02)
        assert va.get_last_description() == "description simulée"
    finally:
        va.set_mode("off")
        va.stop()
    assert cam.mode == "off"
