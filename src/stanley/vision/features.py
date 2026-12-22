"""Extraction des caractéristiques géométriques d'une main (21 points MediaPipe).

Tout est normalisé par la taille de la main (poignet → base du majeur) afin
d'être indépendant de la distance à la caméra (50-80 cm) et de la résolution.
Fonctions pures, sans dépendance à MediaPipe : testables avec des points
synthétiques.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

# Indices des points MediaPipe Hands
WRIST = 0
THUMB_MCP, THUMB_IP, THUMB_TIP = 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_TIP = 9, 12
RING_MCP = 13
PINKY_MCP, PINKY_TIP = 17, 20

FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
FINGER_RATIO_EXTENDED = 1.08  # d(poignet, bout) / d(poignet, articulation) > seuil
THUMB_EXTENDED_RATIO = 0.50  # d(bout du pouce, base index) / taille de la main
MIN_PALM_SCORE = 0.12  # aire signée normalisée minimale pour juger l'orientation


@dataclass
class HandFeatures:
    present: bool = False
    handedness: str = "Right"  # côté réel de la main (Left/Right)
    handedness_raw: str = ""
    confidence: float = 0.0
    hand_size: float = 0.0
    extended: list[bool] = field(default_factory=lambda: [False] * 5)
    finger_count: int = 0  # nombre de doigts étendus parmi index..auriculaire
    thumb_extended: bool = False
    pinch_ratio: float = 1.0  # d(pouce, index) / taille de la main
    pinch_distance: float = 0.0  # distance brute (normalisée image)
    palm_facing: bool = False
    palm_score: float = 0.0
    pointer: tuple[float, float] = (0.5, 0.5)  # index, miroir horizontal prêt pour l'UI
    index_tip: tuple[float, float] = (0.5, 0.5)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["pointer"] = [round(self.pointer[0], 4), round(self.pointer[1], 4)]
        d["index_tip"] = [round(self.index_tip[0], 4), round(self.index_tip[1], 4)]
        return d


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def extract_features(
    landmarks: Sequence[Sequence[float]] | np.ndarray,
    handedness_label: str = "Right",
    handedness_score: float = 0.0,
    *,
    flip_handedness_label: bool = True,
) -> HandFeatures:
    """Calcule les features à partir de 21 points normalisés (x, y, [z])."""
    pts = np.asarray(landmarks, dtype=float)[:, :2]
    if pts.shape[0] < 21:
        return HandFeatures(present=False)

    wrist = pts[WRIST]
    hand_size = _dist(pts[MIDDLE_MCP], wrist)
    if hand_size < 1e-4:
        return HandFeatures(present=False)
    safe_size = max(hand_size, 1e-4)

    # --- Extension des doigts (index à auriculaire) ---
    extended: list[bool] = [False]
    for tip, pip in ((INDEX_TIP, INDEX_PIP), (MIDDLE_TIP, 10), (16, 14), (PINKY_TIP, 18)):
        d_tip = _dist(pts[tip], wrist)
        d_pip = _dist(pts[pip], wrist)
        extended.append(d_tip > d_pip * FINGER_RATIO_EXTENDED)
    finger_count = int(sum(extended[1:]))

    # --- Pouce : éloigné de la base de l'index quand il est tendu ---
    thumb_ratio = _dist(pts[THUMB_TIP], pts[INDEX_MCP]) / safe_size
    thumb_extended = thumb_ratio > THUMB_EXTENDED_RATIO
    extended[0] = thumb_extended

    # --- Pincement : distance pouce / index normalisée ---
    pinch_distance = _dist(pts[THUMB_TIP], pts[INDEX_TIP])
    pinch_ratio = pinch_distance / safe_size

    # --- Orientation de la paume ---
    # Aire signée du triangle (poignet, base index, base auriculaire).
    # Image non miroir : main droite paume vers la caméra => aire positive.
    v_index = pts[INDEX_MCP] - wrist
    v_pinky = pts[PINKY_MCP] - wrist
    cross = float(v_index[0] * v_pinky[1] - v_index[1] * v_pinky[0])
    palm_score = cross / (safe_size * safe_size)
    actual_side = handedness_label
    if flip_handedness_label:
        actual_side = "Left" if handedness_label == "Right" else "Right"
    if abs(palm_score) < MIN_PALM_SCORE:
        palm_facing = False
    else:
        palm_facing = (palm_score > 0) if actual_side == "Right" else (palm_score < 0)

    ix, iy = float(pts[INDEX_TIP][0]), float(pts[INDEX_TIP][1])
    pointer = (float(np.clip(1.0 - ix, 0.0, 1.0)), float(np.clip(iy, 0.0, 1.0)))

    return HandFeatures(
        present=True,
        handedness=actual_side,
        handedness_raw=handedness_label,
        confidence=float(np.clip(handedness_score, 0.0, 1.0)),
        hand_size=round(hand_size, 5),
        extended=extended,
        finger_count=finger_count,
        thumb_extended=thumb_extended,
        pinch_ratio=round(pinch_ratio, 4),
        pinch_distance=round(pinch_distance, 5),
        palm_facing=palm_facing,
        palm_score=round(palm_score, 4),
        pointer=pointer,
        index_tip=(ix, iy),
    )


def select_primary(hands: list[HandFeatures], previous_label: str | None = None) -> int:
    """Choisit la main « primaire » qui pilote les gestes du menu.

    Priorité : la main déjà suivie (même côté) pour éviter que les événements
    sautent d'une main à l'autre, sinon la main la plus confiante. La seconde
    main reste exposée (curseur, pincement) pour la manipulation 3D.
    """
    if not hands:
        return -1
    if len(hands) == 1:
        return 0
    if previous_label:
        for i, h in enumerate(hands):
            if h.handedness == previous_label:
                return i
    return max(range(len(hands)), key=lambda i: hands[i].confidence)
