"""Tests du mode suivi (zone morte, signes, perte de visage, recentrage)."""

from __future__ import annotations

import pytest

from stanley.vision.camera_ptz import UvcCameraController
from stanley.vision.faces import FaceDetection, pick_largest_face
from stanley.vision.follow import FollowController


def _face(cx: float, cy: float = 0.5, w: float = 0.2, h: float = 0.2) -> FaceDetection:
    return FaceDetection(cx=cx, cy=cy, width=w, height=h, score=0.9)


def test_pick_largest_face():
    petit = _face(0.2, w=0.1, h=0.1)
    grand = _face(0.6, w=0.3, h=0.2)
    moyen = _face(0.5, w=0.2, h=0.2)
    assert pick_largest_face([]) is None
    assert pick_largest_face([petit, grand, moyen]) is grand


def test_zone_morte_10_pourcent_aucun_mouvement():
    cam = UvcCameraController()
    follow = FollowController(cam)
    # dx = +0.09 (dans la zone morte), dy = -0.09
    assert follow.update(_face(0.59, 0.41), now=0.0) is False
    assert cam.position.pan == 0.0
    assert cam.position.tilt == 0.0
    # Pile sur la borne de 10 % : toujours dans la zone morte
    assert follow.update(_face(0.60, 0.40), now=0.2) is False
    assert cam.position.pan == 0.0
    assert cam.position.tilt == 0.0


def test_signes_calibres_et_correction_proportionnelle():
    cam = UvcCameraController()
    follow = FollowController(cam)
    # Visage à droite (dx=+0.2) et en haut (dy=-0.2)
    assert follow.update(_face(0.70, 0.30), now=0.0) is True
    # Hors zone morte : erreur = 0.1
    # pan = -0.1 * 45 = -4.5 (caméra tourne à droite)
    # tilt = +0.1 * 35 = +3.5 (caméra monte)
    assert cam.position.pan == pytest.approx(-4.5)
    assert cam.position.tilt == pytest.approx(3.5)

    # Écart deux fois plus grand (hors zone morte 0.2) → correction double,
    # mais bornée par max_step.
    cam2 = UvcCameraController()
    follow2 = FollowController(cam2)
    follow2.update(_face(0.80, 0.20), now=0.0)
    assert cam2.position.pan == pytest.approx(-9.0)  # -0.2 * 45
    assert cam2.position.tilt == pytest.approx(7.0)  # 0.2 * 35

    # Écart très grand → borné à 12° pan / 8° tilt
    cam3 = UvcCameraController()
    follow3 = FollowController(cam3)
    follow3.update(_face(1.0, 0.0), now=0.0)
    assert cam3.position.pan == pytest.approx(-12.0)
    assert cam3.position.tilt == pytest.approx(8.0)


def test_throttle_200ms():
    cam = UvcCameraController()
    follow = FollowController(cam)
    assert follow.update(_face(0.75), now=0.0) is True
    pan1 = cam.position.pan
    assert follow.update(_face(0.75), now=0.1) is False
    assert cam.position.pan == pan1
    assert follow.update(_face(0.75), now=0.19) is False
    assert follow.update(_face(0.75), now=0.20) is True
    assert cam.position.pan < pan1


def test_visage_perdu_attente_3s_puis_balayage_derniere_direction_puis_home_15s():
    cam = UvcCameraController()
    home_calls = 0
    real_home = cam.home

    def counted_home() -> None:
        nonlocal home_calls
        home_calls += 1
        real_home()

    cam.home = counted_home  # type: ignore[method-assign]
    follow = FollowController(cam)

    # Visage à droite → caméra tourne à droite (pan négatif)
    follow.update(_face(0.80), now=0.0)
    assert cam.position.pan == pytest.approx(-9.0)
    assert follow.sweep_direction == -1

    # Perte : pendant 3 s on ne bouge pas
    follow.update(None, now=0.5)
    follow.update(None, now=2.9)
    assert cam.position.pan == pytest.approx(-9.0)

    # Après 3 s : balayage vers la droite (pan encore plus négatif), toutes les 0.4 s
    assert follow.update(None, now=3.0) is True
    assert cam.position.pan == pytest.approx(-15.0)
    assert follow.update(None, now=3.2) is False
    assert follow.update(None, now=3.4) is True
    assert cam.position.pan == pytest.approx(-21.0)
    assert cam.position.tilt == 0.0

    # À 15 s sans visage : retour au centre une seule fois
    assert follow.update(None, now=15.0) is True
    assert cam.position.pan == 0.0
    assert home_calls == 1
    assert follow.recentered is True
    assert follow.update(None, now=15.5) is False
    assert follow.update(None, now=20.0) is False
    assert home_calls == 1
    assert cam.position.pan == 0.0


def test_balayage_vers_la_gauche_si_visage_etait_a_gauche():
    cam = UvcCameraController()
    follow = FollowController(cam)
    follow.update(_face(0.20), now=0.0)
    assert cam.position.pan > 0.0
    assert follow.sweep_direction == 1
    pan_avant = cam.position.pan
    follow.update(None, now=0.5)
    assert follow.update(None, now=3.0) is True
    assert cam.position.pan > pan_avant


def test_visage_retrouve_annule_perte_et_recentrage():
    cam = UvcCameraController()
    follow = FollowController(cam)
    follow.update(_face(0.80), now=0.0)
    follow.update(None, now=0.5)
    follow.update(None, now=3.5)  # balaye
    follow.update(None, now=16.0)  # home
    assert cam.position.pan == 0.0
    assert follow.recentered is True

    # Visage retrouvé : plus de drapeau recentré ; on peut suivre à nouveau
    assert follow.update(_face(0.54), now=16.2) is False  # dans la zone morte
    assert follow.recentered is False
    assert follow.update(_face(0.80), now=16.4) is True
    assert cam.position.pan < 0.0


def test_balayage_respecte_les_limites():
    cam = UvcCameraController()
    follow = FollowController(cam)
    cam.move_to(-88.0, 0.0)
    follow._sweep_dir = -1  # vers la droite
    follow._last_seen = 0.0
    # Visage jamais vu avant, déjà au-delà du délai de grâce
    follow.update(None, now=4.0)
    follow._last_seen = 0.0
    follow._last_sweep_at = float("-inf")
    assert follow.update(None, now=3.0) is False
    assert cam.position.pan == -88.0


def test_gaze_scan_complet_sans_conflit_bail_et_centre_depuis_bord():
    import numpy as np

    from stanley.vision.camera_manager import CameraManager
    from stanley.vision.gaze import GazeController

    mgr = CameraManager()
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    visited_pans: list[float] = []

    class FakeDet:
        def __init__(self) -> None:
            self.target_pan = -70.0

        def detect_largest(self, _frame, _ts):
            pan = mgr.position.pan
            visited_pans.append(round(pan, 1))
            if abs(pan - self.target_pan) <= 25.0:
                # À pan=-70° exactement, le visage est proche du bord (cx=0.88).
                # Plus pan se rapproche de -90° (en tournant à droite), plus cx se centre.
                cx = max(0.5, 0.88 + (pan - self.target_pan) / 55.0)
                return _face(cx, 0.5)
            return None

    gaze = GazeController(
        mgr,
        lambda: frame,
        face_detector=FakeDet(),
        settle_s=0.0,
        max_steps=5,
        deadzone=0.08,
        scan_steps=7,
    )
    result = gaze.look_at_user()
    assert result["ok"] is True
    assert result["found"] is True
    assert result["centered"] is True
    # Le balayage a bien atteint pan=-70° sans conflit_proprietaire
    assert -70.0 in visited_pans
    # Le bail est proprement libéré à la fin
    assert mgr.state()["owner"] is None
