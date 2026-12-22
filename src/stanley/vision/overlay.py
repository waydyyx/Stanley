"""Dessin du squelette et du HUD sur une copie de la frame (aperçu diagnostic).

La copie annotée reste en mémoire (JPEG) pour le flux MJPEG local ; rien n'est
enregistré sur disque.
"""

from __future__ import annotations

import cv2
import numpy as np

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

_COLOR_DEFAULT = (235, 190, 90)   # BGR bleu-cyan
_COLOR_OPEN = (255, 210, 70)      # cyan clair
_COLOR_PINCH = (120, 255, 130)    # vert
_COLOR_FIST = (130, 130, 255)     # rouge-orangé
_COLOR_DIM = (110, 110, 110)


def annotate_frame(
    frame: np.ndarray,
    landmarks: np.ndarray | list[np.ndarray] | None,
    snap: dict,
    *,
    mirror: bool = True,
) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]

    if landmarks is not None and not isinstance(landmarks, list):
        landmarks = [landmarks]
    for hand_idx, lm in enumerate(landmarks or []):
        pts = [(int(p[0] * w), int(p[1] * h)) for p in lm]
        if hand_idx == 0:
            # Main primaire : couleur selon l'état validé
            if snap.get("pinch_active"):
                color, thick = _COLOR_PINCH, 2
            elif snap.get("open_active"):
                color, thick = _COLOR_OPEN, 2
            elif snap.get("fist_active"):
                color, thick = _COLOR_FIST, 2
            else:
                color, thick = _COLOR_DEFAULT, 1
        else:
            color, thick = _COLOR_DIM, 1
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts[a], pts[b], color, thick, cv2.LINE_AA)
        for i, p in enumerate(pts):
            cv2.circle(out, p, 4 if i in (4, 8) else 3, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, p, 4 if i in (4, 8) else 3, color, 1, cv2.LINE_AA)
        # Segment pouce-index = mesure du pincement
        if hand_idx == 0:
            p_color = (0, 70, 255) if snap.get("pinch_raw") else _COLOR_DIM
        else:
            p_color = _COLOR_DIM
        cv2.line(out, pts[4], pts[8], p_color, 2, cv2.LINE_AA)

    if mirror:
        out = cv2.flip(out, 1)

    # HUD texte
    lines: list[tuple[str, tuple[int, int, int]]] = []
    hand_count = int(snap.get("hand_count") or (1 if snap.get("hand_present") else 0))
    if not snap.get("hand_present"):
        lines.append(("AUCUNE MAIN", _COLOR_DIM))
    else:
        count_txt = f"  [{hand_count} main{'s' if hand_count > 1 else ''}]" if hand_count > 1 else ""
        lines.append((f"main: {snap.get('handedness', '-')}{count_txt}  conf {snap.get('confidence', 0):.2f}", (230, 230, 230)))
        lines.append((f"doigts: {snap.get('finger_count', 0)}/4  paume: {'oui' if snap.get('palm_facing') else 'non'}", (230, 230, 230)))
        lines.append((f"pincement: {snap.get('pinch_ratio', 0):.2f}", _COLOR_PINCH if snap.get("pinch_active") else (230, 230, 230)))
        states = []
        if snap.get("open_active"):
            states.append(("MAIN OUVERTE", _COLOR_OPEN))
        if snap.get("fist_active"):
            states.append(("POING", _COLOR_FIST))
        if snap.get("pinch_active"):
            states.append(("PINCEMENT", _COLOR_PINCH))
        if states:
            lines.append((" + ".join(s for s, _ in states), states[0][1]))
    y = 24
    for text, color in lines:
        cv2.putText(out, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        y += 24
    return out


def encode_jpeg(frame: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return b""
    return buf.tobytes()
