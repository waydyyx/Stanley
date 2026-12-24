"""Ancrage spatial par marqueurs ArUco pour le mode AR CAM.

Approximation honnête : la webcam est monoculaire et non calibrée usine. On
estime les paramètres intrinsèques à partir d'un champ de vision horizontal
supposé (même hypothèse que le suivi PTZ). La pose d'un marqueur plan connu
est estimée par solvePnP (homographie) ; elle permet de poser des objets
virtuels sur un repère réel et de les garder ancrés quand la caméra bouge tant
que le marqueur reste visible. Ce n'est ni du SLAM ni une reconstruction 3D de
la pièce. Si le marqueur est perdu, l'ancrage passe en « incertain » puis
« perdu » : l'interface l'indique sans prétendre garder une pose fiable.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from ..config import Scene3DSettings

FOV_H_DEG = 66.8


def _dict_for(name: str):
    aruco = cv2.aruco
    key = str(name or "DICT_4X4_50").upper()
    if not key.startswith("DICT_"):
        key = "DICT_" + key
    dict_id = getattr(aruco, key, None)
    if dict_id is None:
        dict_id = aruco.DICT_4X4_50
    return aruco.getPredefinedDictionary(dict_id)


def default_camera_matrix(width: int, height: int) -> np.ndarray:
    """Intrinsics estimées (hypothèse FOV ~66,8° horizontal, pixels carrés)."""
    w = max(1, int(width))
    h = max(1, int(height))
    fx = (w / 2.0) / math.tan(math.radians(FOV_H_DEG / 2.0))
    fy = fx
    return np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass
class AnchorObservation:
    present: bool = False
    marker_id: int | None = None
    corners: list[list[float]] = field(default_factory=list)  # 4 coins normalisés (x,y)
    center: list[float] | None = None
    rvec: list[float] | None = None
    tvec: list[float] | None = None  # mètres, repère caméra OpenCV (x droite, y bas, z avant)
    distance_m: float | None = None
    status: str = "searching"  # anchored | uncertain | lost | searching
    ts: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "present": self.present,
            "marker_id": self.marker_id,
            "corners": self.corners,
            "center": self.center,
            "rvec": self.rvec,
            "tvec": self.tvec,
            "distance_m": self.distance_m,
            "status": self.status,
            "ts": self.ts,
        }


class AnchorTracker:
    """Détecte un marqueur ArUco et estime sa pose par rapport à la caméra."""

    def __init__(
        self,
        *,
        marker_size_m: float = 0.10,
        dictionary: str = "DICT_4X4_50",
        lost_after_s: float = 0.6,
        clock=time.monotonic,
    ) -> None:
        self.marker_size_m = max(0.01, float(marker_size_m))
        self.dictionary_name = dictionary
        self._dict = _dict_for(dictionary)
        self._lost_after_s = max(0.0, float(lost_after_s))
        self._clock = clock
        self._lock = threading.Lock()
        self._last_seen: float | None = None
        self._last_marker: int | None = None
        self._last_obs = AnchorObservation()
        try:
            self._aruco_detector = cv2.aruco.ArucoDetector(self._dict, cv2.aruco.DetectorParameters())
        except Exception:
            self._aruco_detector = None

    def configure(self, settings: Scene3DSettings) -> None:
        with self._lock:
            self.marker_size_m = max(0.01, float(settings.marker_size_m))
            if settings.marker_dict != self.dictionary_name:
                self.dictionary_name = settings.marker_dict
                self._dict = _dict_for(self.dictionary_name)
                try:
                    self._aruco_detector = cv2.aruco.ArucoDetector(self._dict, cv2.aruco.DetectorParameters())
                except Exception:
                    self._aruco_detector = None
            self._lost_after_s = max(0.0, float(settings.anchor_lost_after_s))

    def _detect_markers(self, gray: np.ndarray):
        if self._aruco_detector is not None:
            corners, ids, _ = self._aruco_detector.detectMarkers(gray)
            return corners, ids
        params = cv2.aruco.DetectorParameters()
        return cv2.aruco.detectMarkers(gray, self._dict, parameters=params)[:2]

    def detect(self, frame_bgr: np.ndarray, now: float | None = None) -> AnchorObservation:
        t = self._clock() if now is None else float(now)
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return self._lost(t)
        h, w = frame_bgr.shape[:2]
        if h < 8 or w < 8:
            return self._lost(t)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if frame_bgr.ndim == 3 else frame_bgr
        try:
            corners_list, ids = self._detect_markers(gray)
        except Exception:
            return self._lost(t)
        if ids is None or len(ids) == 0 or not corners_list:
            return self._lost(t)
        # Choisit le marqueur dont le centre est le plus proche du centre image
        # (le plus grand à taille égale).
        best_idx = 0
        best_score = float("inf")
        for i, pts in enumerate(corners_list):
            arr = np.asarray(pts, dtype=np.float32).reshape(-1, 2)
            cx, cy = float(arr[:, 0].mean()), float(arr[:, 1].mean())
            area = float(cv2.contourArea(arr)) if len(arr) >= 3 else 0.0
            score = math.hypot((cx - w / 2.0) / w, (cy - h / 2.0) / h) - area / float(w * h) * 0.1
            if score < best_score:
                best_score = score
                best_idx = i
        marker_id = int(np.asarray(ids).reshape(-1)[best_idx])
        pts = np.asarray(corners_list[best_idx], dtype=np.float32).reshape(-1, 2)
        if pts.shape[0] != 4:
            return self._lost(t)
        norm_corners = [[round(float(x) / w, 5), round(float(y) / h, 5)] for x, y in pts]
        center = [round(float(pts[:, 0].mean()) / w, 5), round(float(pts[:, 1].mean()) / h, 5)]
        # Pose par solvePnP : coins du marqueur dans l'ordre TL, TR, BR, BL.
        s = self.marker_size_m / 2.0
        obj_pts = np.array([[-s, -s, 0.0], [s, -s, 0.0], [s, s, 0.0], [-s, s, 0.0]], dtype=np.float64)
        cam_matrix = default_camera_matrix(w, h)
        dist = np.zeros((5, 1), dtype=np.float64)
        rvec: list[float] | None = None
        tvec: list[float] | None = None
        distance: float | None = None
        try:
            ok, r, tv = cv2.solvePnP(obj_pts, pts.astype(np.float64), cam_matrix, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                rvec = [round(float(v), 5) for v in np.asarray(r).reshape(-1)]
                tvec = [round(float(v), 5) for v in np.asarray(tv).reshape(-1)]
                distance = round(float(np.linalg.norm(tv)), 4)
        except Exception:
            pass
        obs = AnchorObservation(
            present=True,
            marker_id=marker_id,
            corners=norm_corners,
            center=center,
            rvec=rvec,
            tvec=tvec,
            distance_m=distance,
            status="anchored",
            ts=t,
        )
        with self._lock:
            self._last_seen = t
            self._last_marker = marker_id
            self._last_obs = obs
        return obs

    def _lost(self, now: float) -> AnchorObservation:
        with self._lock:
            last_seen = self._last_seen
            marker_id = self._last_marker
        if last_seen is None:
            obs = AnchorObservation(status="searching", ts=now)
        elif now - last_seen > self._lost_after_s:
            obs = AnchorObservation(marker_id=marker_id, status="lost", ts=now)
        else:
            obs = AnchorObservation(marker_id=marker_id, status="uncertain", ts=now)
        with self._lock:
            self._last_obs = obs
        return obs

    def reset(self) -> None:
        with self._lock:
            self._last_seen = None
            self._last_marker = None
            self._last_obs = AnchorObservation()

    def state(self) -> dict[str, Any]:
        with self._lock:
            out = self._last_obs.to_dict()
            out.update(
                {
                    "dictionary": self.dictionary_name,
                    "marker_size_m": self.marker_size_m,
                    "method": "aruco_solvePnP_approx",
                }
            )
            return out
