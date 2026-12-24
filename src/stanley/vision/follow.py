"""Logique du mode suivi (follow) : garder le visage centré avec la caméra PTZ.

Signes calibrés sur l'EMEET PIXY :
- visage à droite (dx > 0) → tourner la caméra à droite → delta pan < 0 ;
- visage en haut (dy < 0)  → monter la caméra         → delta tilt > 0.

Zone morte de 10 % autour du centre, correction proportionnelle à l'écart,
au plus une décision toutes les 200 ms. Visage perdu : attente 3 s, balayage
vers la dernière direction connue, puis retour au centre après 15 s.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

from .camera_ptz import CameraController
from .faces import FaceDetection


class FollowController:
    def __init__(
        self,
        camera: CameraController,
        *,
        clock: Callable[[], float] = time.monotonic,
        deadzone: float = 0.10,
        pan_gain: float = 45.0,   # degrés par écart normalisé (hors zone morte)
        tilt_gain: float = 35.0,  # degrés par écart normalisé (hors zone morte)
        max_step_pan: float = 12.0,
        max_step_tilt: float = 8.0,
        order_interval_s: float = 0.2,
        lost_wait_s: float = 3.0,
        recenter_after_s: float = 15.0,
        sweep_interval_s: float = 0.4,
        sweep_step_pan: float = 6.0,
        sweep_direction: int = 1,
    ) -> None:
        self._camera = camera
        self._clock = clock
        self._deadzone = max(0.0, float(deadzone))
        self._pan_gain = float(pan_gain)
        self._tilt_gain = float(tilt_gain)
        self._max_step_pan = max(0.0, float(max_step_pan))
        self._max_step_tilt = max(0.0, float(max_step_tilt))
        self._order_interval_s = max(0.0, float(order_interval_s))
        self._lost_wait_s = max(0.0, float(lost_wait_s))
        self._recenter_after_s = max(0.0, float(recenter_after_s))
        self._sweep_interval_s = max(0.0, float(sweep_interval_s))
        self._sweep_step_pan = max(0.0, float(sweep_step_pan))
        self._default_sweep_dir = 1 if sweep_direction >= 0 else -1
        self.reset()

    def reset(self) -> None:
        self._last_seen: float | None = None
        self._last_dx = 0.0
        self._last_dy = 0.0
        # Direction de balayage en delta pan : -1 = droite, +1 = gauche.
        self._sweep_dir = self._default_sweep_dir
        self._last_order_at = float("-inf")
        self._last_sweep_at = float("-inf")
        self._recentered = False

    # ------------------------------------------------------------ propriétés debug
    @property
    def sweep_direction(self) -> int:
        return self._sweep_dir

    @property
    def recentered(self) -> bool:
        return self._recentered

    # ------------------------------------------------------------------- update
    def update(self, face: FaceDetection | None, now: float | None = None) -> bool:
        """Traite une détection (ou son absence). Retourne True si un ordre est émis."""
        t = self._clock() if now is None else float(now)
        if face is None:
            return self._update_lost(t)

        # Visage retrouvé : on annule l'état "perdu / recentré".
        self._recentered = False
        dx = float(face.cx) - 0.5
        dy = float(face.cy) - 0.5
        self._last_dx = dx
        self._last_dy = dy
        self._last_seen = t
        # Mémorise la dernière direction utile (vers où la caméra doit aller).
        if abs(dx) > 0.02:
            self._sweep_dir = -1 if dx > 0 else 1

        if t - self._last_order_at < self._order_interval_s - 1e-9:
            return False

        moved = False
        if abs(dx) > self._deadzone:
            # Écart signé hors zone morte, correction proportionnelle bornée.
            err = dx - math.copysign(self._deadzone, dx)
            delta_pan = _clamp(-err * self._pan_gain, self._max_step_pan)
            self._camera.move_pan(delta_pan)
            if abs(delta_pan) > 1e-9:
                self._sweep_dir = -1 if delta_pan < 0 else 1
                moved = True

        if abs(dy) > self._deadzone:
            err_y = dy - math.copysign(self._deadzone, dy)
            delta_tilt = _clamp(-err_y * self._tilt_gain, self._max_step_tilt)
            self._camera.move_tilt(delta_tilt)
            if abs(delta_tilt) > 1e-9:
                moved = True

        if moved:
            self._last_order_at = t
        return moved

    # -------------------------------------------------------------------- perte
    def _update_lost(self, now: float) -> bool:
        if self._last_seen is None:
            # Première frame sans visage : le délai de grâce démarre maintenant.
            self._last_seen = now
        lost_for = now - self._last_seen

        if lost_for < self._lost_wait_s:
            return False

        if lost_for >= self._recenter_after_s:
            if not self._recentered:
                self._camera.home()
                self._recentered = True
                return True
            return False

        # Entre 3 s et 15 s : balayage par pas vers la dernière direction connue.
        if now - self._last_sweep_at < self._sweep_interval_s - 1e-9:
            return False
        step = self._sweep_step_pan * self._sweep_dir
        pos = self._camera.position
        limits = self._camera.limits
        next_pan = pos.pan + step
        if next_pan < limits["pan_min"] - 1e-9 or next_pan > limits["pan_max"] + 1e-9:
            return False
        if abs(step) < 1e-9:
            return False
        self._camera.move_pan(step)
        self._last_sweep_at = now
        return True


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))
