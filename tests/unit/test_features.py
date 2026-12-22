"""Tests des features géométriques avec des mains synthétiques (sans caméra)."""

from __future__ import annotations

import numpy as np
import pytest

from stanley.vision.features import extract_features

# Landmarks canoniques en "unités main" (x vers la droite vue caméra, y vers le haut).
# Main DROITE paume face caméra, doigts vers le haut :
# le pouce et l'index sont à gauche dans l'image (x négatif).
_OPEN: dict[int, tuple[float, float]] = {
    0: (0.00, 0.00),   # poignet
    1: (-0.25, 0.15), 2: (-0.45, 0.35), 3: (-0.60, 0.50), 4: (-0.75, 0.62),
    5: (-0.30, 0.90), 6: (-0.32, 1.25), 7: (-0.33, 1.45), 8: (-0.34, 1.65),
    9: (0.00, 1.00), 10: (0.00, 1.35), 11: (0.00, 1.55), 12: (0.00, 1.75),
    13: (0.22, 0.92), 14: (0.24, 1.25), 15: (0.25, 1.43), 16: (0.26, 1.60),
    17: (0.40, 0.82), 18: (0.45, 1.05), 19: (0.47, 1.18), 20: (0.49, 1.30),
}

# Pincement : pouce et index joints, majeur/annulaire/auriculaire tendus.
_PINCH = {
    **_OPEN,
    3: (-0.50, 0.80), 4: (-0.34, 1.03),
    6: (-0.36, 0.95), 7: (-0.35, 1.0), 8: (-0.34, 1.04),
}

# Poing fermé : doigts recroquevillés, pouce replié.
_FIST = {
    **_OPEN,
    3: (-0.30, 0.55), 4: (-0.20, 0.70),
    6: (-0.31, 0.95), 7: (-0.31, 0.72), 8: (-0.30, 0.45),
    10: (0.00, 1.05), 11: (0.00, 0.78), 12: (0.00, 0.50),
    14: (0.22, 0.95), 15: (0.23, 0.72), 16: (0.24, 0.48),
    18: (0.42, 0.88), 19: (0.44, 0.70), 20: (0.46, 0.52),
}


def _to_landmarks(hand: dict[int, tuple[float, float]], scale: float = 0.2) -> np.ndarray:
    """Convertit en coordonnées image normalisées (poignet en (0.5, 0.85))."""
    pts = np.zeros((21, 3), dtype=float)
    for i, (x, y) in hand.items():
        pts[i, 0] = 0.5 + x * scale
        pts[i, 1] = 0.85 - y * scale
    return pts


def test_main_ouverte():
    f = extract_features(_to_landmarks(_OPEN), "Left", 0.98)  # "Left" brut => Right réel
    assert f.present
    assert f.handedness == "Right"
    assert f.finger_count == 4
    assert f.palm_facing is True
    assert f.pinch_ratio > 0.8
    assert f.confidence == pytest.approx(0.98)
    assert f.pointer[0] == pytest.approx(1.0 - _to_landmarks(_OPEN)[8, 0], abs=1e-3)


def test_pincement():
    f = extract_features(_to_landmarks(_PINCH), "Left", 0.97)
    assert f.present
    assert f.pinch_ratio < 0.10
    assert f.finger_count == 3
    assert f.palm_facing is True


def test_poing():
    f = extract_features(_to_landmarks(_FIST), "Left", 0.95)
    assert f.finger_count == 0
    assert f.thumb_extended is False
    # Le ratio brut peut être petit, mais la machine d'états exige >= 2 doigts étendus.
    assert f.palm_facing is True


def test_invariance_echelle():
    petit = extract_features(_to_landmarks(_PINCH, scale=0.10), "Left", 0.97)
    grand = extract_features(_to_landmarks(_PINCH, scale=0.35), "Left", 0.97)
    assert petit.pinch_ratio == pytest.approx(grand.pinch_ratio, abs=1e-6)
    assert petit.finger_count == grand.finger_count == 3


def test_inversion_etiquette():
    lm = _to_landmarks(_OPEN)
    f = extract_features(lm, "Left", 0.9, flip_handedness_label=False)
    assert f.handedness == "Left"
    # Géométrie de main droite => considérée dos de main si l'étiquette dit "Left"
    assert f.palm_facing is False


def test_points_insuffisants():
    f = extract_features(np.zeros((5, 3)), "Left", 0.9)
    assert f.present is False


def test_select_primary():
    from stanley.vision.features import HandFeatures, select_primary

    a = HandFeatures(present=True, handedness="Right", confidence=0.7)
    b = HandFeatures(present=True, handedness="Left", confidence=0.9)

    assert select_primary([]) == -1
    assert select_primary([a]) == 0
    # pas d'historique : la plus confiante gagne
    assert select_primary([a, b]) == 1
    # historique "Right" : on garde la main déjà suivie
    assert select_primary([b, a], previous_label="Right") == 1
    assert select_primary([a, b], previous_label="Right") == 0
    # étiquette inconnue : la plus confiante
    assert select_primary([a, b], previous_label="Left") == 1
