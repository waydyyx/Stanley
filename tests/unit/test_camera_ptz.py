"""Tests du contrôleur PTZ UVC (file d'ordres, limites, cadence) sans matériel."""

from __future__ import annotations

import cv2
import pytest

from stanley.vision.camera_ptz import (
    UvcCameraController,
    list_serial_ports,
)


class FakeCap:
    def __init__(self, fail: bool = False) -> None:
        self.calls: list[tuple[int, float]] = []
        self.fail = fail

    def set(self, prop: int, value: float) -> bool:
        self.calls.append((int(prop), float(value)))
        if self.fail:
            raise RuntimeError("échec simulé")
        return True

    def values(self, prop: int) -> list[float]:
        return [v for p, v in self.calls if p == int(prop)]


def test_limites_par_defaut_et_clamp():
    cam = UvcCameraController()
    assert cam.limits["pan_min"] == -90.0
    assert cam.limits["pan_max"] == 90.0
    assert cam.limits["tilt_min"] == -30.0
    assert cam.limits["tilt_max"] == 30.0

    cam.move_pan(500)
    assert cam.position.pan == 90.0
    cam.move_pan(-1000)
    assert cam.position.pan == -90.0
    cam.move_tilt(500)
    assert cam.position.tilt == 30.0
    cam.move_tilt(-1000)
    assert cam.position.tilt == -30.0
    cam.set_zoom(50)
    assert cam.position.zoom == 10.0
    cam.set_zoom(0)
    assert cam.position.zoom == 1.0


def test_file_et_coalescence_aucun_ordre_sans_service():
    cam = UvcCameraController()
    cap = FakeCap()
    assert cam.service(cap, now=0.0) is False
    assert cap.calls == []

    cam.move_pan(10)
    cam.move_pan(5)  # cible absolue finale = 15, pas de backlog
    cam.move_tilt(4)
    assert cam.position.pan == 15.0
    assert cam.position.tilt == 4.0
    assert cam.pending_count == 1
    assert cap.calls == []  # rien n'est envoyé hors du thread vision

    assert cam.service(cap, now=1.0) is True
    assert cap.values(cv2.CAP_PROP_PAN) == [15.0]
    assert cap.values(cv2.CAP_PROP_TILT) == [4.0]
    assert cam.pending_count == 0
    assert cam.service(cap, now=2.0) is False


def test_au_plus_un_ordre_toutes_les_200ms():
    cam = UvcCameraController()
    cap = FakeCap()

    cam.move_pan(5)
    assert cam.service(cap, now=10.0) is True
    assert len(cap.values(cv2.CAP_PROP_PAN)) == 1

    cam.move_pan(5)
    cam.move_tilt(3)
    assert cam.service(cap, now=10.05) is False
    assert cam.service(cap, now=10.19) is False
    assert len(cap.values(cv2.CAP_PROP_PAN)) == 1
    assert cam.pending_count == 1

    assert cam.service(cap, now=10.20) is True
    assert cap.values(cv2.CAP_PROP_PAN)[-1] == 10.0
    assert cap.values(cv2.CAP_PROP_TILT)[-1] == 3.0
    assert len(cap.values(cv2.CAP_PROP_PAN)) == 2

    cam.move_pan(-2)
    assert cam.service(cap, now=10.21) is False
    assert cam.service(cap, now=10.40) is True
    assert cam.orders_sent == 3


def test_zoom_envoye_seulement_si_change_et_home_garde_zoom():
    cam = UvcCameraController()
    cap = FakeCap()
    cam.move_pan(1)
    assert cam.service(cap, now=1.0)
    assert cv2.CAP_PROP_ZOOM not in [p for p, _ in cap.calls]

    cam.set_zoom(2.5)
    assert cam.service(cap, now=1.2)
    assert cap.values(cv2.CAP_PROP_ZOOM) == [2.5]

    cam.move_pan(-1)
    assert cam.service(cap, now=1.4)
    assert cap.values(cv2.CAP_PROP_ZOOM) == [2.5]  # pas renvoyé sans changement

    cam.move_to(12.0, -8.0)
    assert cam.service(cap, now=1.6)
    assert cam.position.pan == 12.0
    assert cam.position.tilt == -8.0
    assert cap.values(cv2.CAP_PROP_PAN)[-1] == 12.0
    assert cap.values(cv2.CAP_PROP_TILT)[-1] == -8.0

    cam.home()
    assert cam.position.pan == 0.0
    assert cam.position.tilt == 0.0
    assert cam.position.zoom == 2.5
    assert cam.service(cap, now=1.8)
    assert cap.values(cv2.CAP_PROP_PAN)[-1] == 0.0
    assert cap.values(cv2.CAP_PROP_TILT)[-1] == 0.0


def test_cap_none_ou_erreur_ne_tue_pas_le_pipeline():
    cam = UvcCameraController()
    cap = FakeCap()
    cam.move_pan(3)
    assert cam.service(None) is False
    assert cam.pending_count == 1  # ordre conservé

    bad = FakeCap(fail=True)
    assert cam.service(bad, now=1.0) is False
    assert cam.pending_count == 0


def test_modes_exclusifs_et_activation():
    cam = UvcCameraController()
    assert cam.mode == "off"
    assert cam.enabled is False

    cam.set_mode("follow")
    assert cam.mode == "follow"
    assert cam.enabled is True
    cam.set_mode("autonomous")
    assert cam.mode == "autonomous"
    assert cam.enabled is True
    cam.set_mode("off")
    assert cam.mode == "off"
    assert cam.enabled is False

    with pytest.raises(ValueError):
        cam.set_mode("invalide")  # type: ignore[arg-type]


def test_limites_personnalisees_et_ports_serie():
    cam = UvcCameraController(pan_min=-20, pan_max=20, tilt_min=-5, tilt_max=5, min_interval_s=0.1)
    cam.move_pan(100)
    cam.move_tilt(-100)
    assert cam.position.pan == 20.0
    assert cam.position.tilt == -5.0
    assert isinstance(list_serial_ports(), list)
