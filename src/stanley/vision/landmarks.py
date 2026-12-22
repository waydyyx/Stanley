"""Détection des points de la main via MediaPipe Hand Landmarker (mode vidéo)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from ..config import HAND_LANDMARKER_MODEL, VisionSettings


@dataclass
class HandObservation:
    landmarks: np.ndarray  # (21, 3) coordonnées normalisées (x, y, z)
    label: str  # étiquette MediaPipe (suppose une image miroir)
    score: float


class HandLandmarkerWrapper:
    """Enveloppe synchrone autour du HandLandmarker MediaPipe.

    Utilise le délégué CPU : ~5-15 ms par image, largement suffisant pour 30 fps
    et plus robuste que le délégué GPU sous Windows.
    """

    def __init__(self, settings: VisionSettings, model_path: Path = HAND_LANDMARKER_MODEL) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Modèle absent : {model_path}. Lance scripts/telecharger_modeles.py hand"
            )
        self.model_path = model_path
        self.num_hands = max(1, int(getattr(settings, "num_hands", 2)))
        self._last_ts = 0
        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=self.num_hands,
            min_hand_detection_confidence=settings.min_detection_confidence,
            min_hand_presence_confidence=settings.min_presence_confidence,
            min_tracking_confidence=settings.min_tracking_confidence,
        )
        self._landmarker = mp_vision.HandLandmarker.create_from_options(options)

    def detect_all(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[HandObservation]:
        """Détecte jusqu'à `num_hands` mains, triées par confiance décroissante."""
        ts = max(int(timestamp_ms), self._last_ts + 1)
        self._last_ts = ts
        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, ts)
        observations: list[HandObservation] = []
        for i, lm in enumerate(result.hand_landmarks or []):
            points = np.array([[p.x or 0.0, p.y or 0.0, p.z or 0.0] for p in lm], dtype=np.float32)
            label, score = "Right", 0.0
            if result.handedness and len(result.handedness) > i and result.handedness[i]:
                cat = result.handedness[i][0]
                label = cat.category_name or "Right"
                score = float(cat.score or 0.0)
            observations.append(HandObservation(landmarks=points, label=label, score=score))
        observations.sort(key=lambda o: o.score, reverse=True)
        return observations

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> HandObservation | None:
        """Main la plus confiante (compatibilité tests et scripts)."""
        obs = self.detect_all(frame_bgr, timestamp_ms)
        return obs[0] if obs else None

    def close(self) -> None:
        try:
            self._landmarker.close()
        except Exception:
            pass


__all__ = ["HandObservation", "HandLandmarkerWrapper", "mp"]
