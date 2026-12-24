"""Reconnaissance d'un doigt pointé et association aux objets de la scène.

Entrée : les 21 landmarks MediaPipe d'une main dans l'image brute (non miroir).
On exige l'index tendu, au moins deux des trois autres doigts repliés, puis on
projette un rayon depuis la base de l'index vers son bout. Les objets candidats
sont classés par angle au rayon ; plusieurs candidats proches = ambiguïté.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import numpy as np

_WRIST = 0
_INDEX_MCP, _INDEX_PIP, _INDEX_DIP, _INDEX_TIP = 5, 6, 7, 8
_OTHER_FINGERS = (
    (9, 10, 11, 12),   # majeur
    (13, 14, 15, 16),  # annulaire
    (17, 18, 19, 20),  # auriculaire
)


@dataclass(frozen=True)
class PointingObservation:
    present: bool
    tip_x: float = 0.0
    tip_y: float = 0.0
    direction_x: float = 0.0
    direction_y: float = 0.0
    ray_end_x: float = 0.0
    ray_end_y: float = 0.0
    confidence: float = 0.0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _scaled(point: np.ndarray, aspect: float) -> np.ndarray:
    # x normalisé sur largeur : on le ramène en unités de hauteur pour les angles.
    return np.array([float(point[0]) * aspect, float(point[1])], dtype=float)


def _dist(a: np.ndarray, b: np.ndarray, aspect: float) -> float:
    return float(np.linalg.norm(_scaled(a, aspect) - _scaled(b, aspect)))


def _finger_extended(lm: np.ndarray, mcp: int, pip: int, tip: int, aspect: float) -> bool:
    tip_wrist = _dist(lm[tip], lm[_WRIST], aspect)
    pip_wrist = _dist(lm[pip], lm[_WRIST], aspect)
    if pip_wrist <= 1e-6:
        return False
    # Un doigt replié garde son bout près du poignet / de la paume.
    return tip_wrist > pip_wrist * 1.12


def _finger_folded(lm: np.ndarray, mcp: int, pip: int, tip: int, aspect: float) -> bool:
    tip_wrist = _dist(lm[tip], lm[_WRIST], aspect)
    mcp_wrist = _dist(lm[mcp], lm[_WRIST], aspect)
    if mcp_wrist <= 1e-6:
        return False
    return tip_wrist <= mcp_wrist * 1.28


def detect_pointing(
    landmarks: Any,
    *,
    score: float = 1.0,
    aspect: float = 4.0 / 3.0,
) -> PointingObservation:
    """Analyse une main et retourne le rayon de pointage si le geste est net."""
    try:
        lm = np.asarray(landmarks, dtype=float)
    except Exception:
        return PointingObservation(False, reason="landmarks_invalides")
    if lm.ndim != 2 or lm.shape[0] < 21 or lm.shape[1] < 2:
        return PointingObservation(False, reason="landmarks_invalides")

    index_ext = _finger_extended(lm, _INDEX_MCP, _INDEX_PIP, _INDEX_TIP, aspect)
    folded_flags = [
        _finger_folded(lm, mcp, pip, tip, aspect) and not _finger_extended(lm, mcp, pip, tip, aspect)
        for mcp, pip, _dip, tip in _OTHER_FINGERS
    ]
    folded_count = sum(1 for f in folded_flags if f)
    if not index_ext:
        return PointingObservation(False, reason="index_non_tendu")
    if folded_count < 2:
        return PointingObservation(False, reason="autres_doigts_non_replies")

    base = _scaled(lm[_INDEX_MCP], aspect)
    tip = _scaled(lm[_INDEX_TIP], aspect)
    direction = tip - base
    norm = float(np.linalg.norm(direction))
    if norm < 0.02:
        return PointingObservation(False, reason="direction_indeterminee")
    direction = direction / norm
    confidence = min(1.0, max(0.0, float(score))) * (0.65 + 0.11 * folded_count + 0.1 * min(1.0, norm * 3.0))
    confidence = min(1.0, confidence)
    tip_x, tip_y = float(lm[_INDEX_TIP][0]), float(lm[_INDEX_TIP][1])
    dir_x = float(direction[0] / aspect)
    dir_y = float(direction[1])
    # Extrémité du rayon dans l'image (longueur ~0.55 en unités hauteur).
    ray_len = 0.55
    ray_end_x = tip_x + float(direction[0]) * ray_len / aspect
    ray_end_y = tip_y + float(direction[1]) * ray_len
    return PointingObservation(
        True,
        tip_x=tip_x,
        tip_y=tip_y,
        direction_x=dir_x,
        direction_y=dir_y,
        ray_end_x=max(0.0, min(1.0, ray_end_x)),
        ray_end_y=max(0.0, min(1.0, ray_end_y)),
        confidence=round(confidence, 3),
    )


def match_pointed_objects(
    pointing: PointingObservation | dict[str, Any],
    objects: Iterable[Any],
    *,
    aspect: float = 4.0 / 3.0,
    cone_deg: float = 18.0,
    ambiguity_margin: float = 0.12,
    min_confidence: float = 0.0,
) -> dict[str, Any]:
    """Retourne l'objet pointé, les candidats proches et l'ambiguïté éventuelle."""
    if isinstance(pointing, dict):
        try:
            pointing = PointingObservation(**pointing)
        except Exception:
            return {"pointing_present": False, "primary": None, "candidates": [], "ambiguous": False}
    if not pointing.present or pointing.confidence < min_confidence:
        return {"pointing_present": False, "primary": None, "candidates": [], "ambiguous": False}

    tip = np.array([pointing.tip_x * aspect, pointing.tip_y], dtype=float)
    direction = np.array([pointing.direction_x * aspect, pointing.direction_y], dtype=float)
    norm = float(np.linalg.norm(direction))
    if norm < 1e-6:
        return {"pointing_present": False, "primary": None, "candidates": [], "ambiguous": False}
    direction = direction / norm

    candidates: list[dict[str, Any]] = []
    for raw in objects:
        item = raw if isinstance(raw, dict) else (
            raw.to_dict() if hasattr(raw, "to_dict") else {}
        )
        name = str(item.get("name", "")).strip()
        if not name or item.get("cx") is None or item.get("cy") is None:
            continue
        obj_conf = float(item.get("confidence", 0.5) or 0.0)
        if obj_conf < min_confidence:
            continue
        center = np.array([float(item["cx"]) * aspect, float(item["cy"])], dtype=float)
        vec = center - tip
        dist = float(np.linalg.norm(vec))
        if dist < 0.04:
            continue  # objet confondu avec la main
        cosine = float(np.dot(direction, vec / dist))
        if cosine <= 0.0:
            continue
        angle = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
        if angle > cone_deg:
            continue
        score = max(0.0, cosine) - 0.04 * dist
        candidates.append(
            {
                "name": name,
                "cx": round(float(item["cx"]), 3),
                "cy": round(float(item["cy"]), 3),
                "angle_deg": round(angle, 1),
                "distance": round(dist, 3),
                "score": round(score, 4),
                "confidence": obj_conf,
            }
        )
    candidates.sort(key=lambda c: c["score"], reverse=True)
    ambiguous = bool(
        len(candidates) >= 2 and candidates[0]["score"] - candidates[1]["score"] < ambiguity_margin
    )
    return {
        "pointing_present": True,
        "primary": candidates[0] if candidates else None,
        "candidates": candidates[:3],
        "ambiguous": ambiguous,
    }
