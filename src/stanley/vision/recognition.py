"""Reconnaissance individuelle locale à partir des visages détectés.

Important : ce module distingue la *détection* (un visage est présent) de la
*reconnaissance* (ce visage correspond au profil enregistré). Il n'utilise pas
de réseau de neurones d'identification : le descripteur est une empreinte
d'apparence locale normalisée (niveaux de gris égalisés + gradients) extraite
du visage recadré. La similarité est un cosinus comparé à un seuil configurable.
Aucune image n'est écrite sur disque : seuls les vecteurs du profil le sont.
Cette approche est légère, 100 % locale, mais moins robuste qu'un modèle
biométrique dédié (variations d'éclairage/pose/lunettes).
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import FaceSettings
from .faces import FaceDetection

DESC_SIZE = 24
DESC_DIM = DESC_SIZE * DESC_SIZE * 3


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def extract_descriptor(frame_bgr: np.ndarray, face: FaceDetection) -> np.ndarray | None:
    """Empreinte d'apparence du visage (vecteur unitaire de dimension fixe)."""
    if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
        return None
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return None
    x0 = int(round((face.cx - face.width / 2.0) * w))
    y0 = int(round((face.cy - face.height / 2.0) * h))
    x1 = int(round((face.cx + face.width / 2.0) * w))
    y1 = int(round((face.cy + face.height / 2.0) * h))
    # Marge légère autour du visage puis recadrage sûr.
    mx = max(1, int((x1 - x0) * 0.08))
    my = max(1, int((y1 - y0) * 0.08))
    x0, y0 = max(0, x0 - mx), max(0, y0 - my)
    x1, y1 = min(w, x1 + mx), min(h, y1 + my)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    crop = frame_bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = cv2.resize(gray, (DESC_SIZE, DESC_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray.astype(np.uint8)).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    vec = np.concatenate([gray.reshape(-1), gx.reshape(-1) * 0.5, gy.reshape(-1) * 0.5])
    vec = vec - float(vec.mean())
    norm = float(np.linalg.norm(vec))
    if norm < 1e-6:
        return None
    return (vec / norm).astype(np.float32)


def descriptor_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    cos = float(np.dot(a, b) / (na * nb))
    # Cosinus de vecteurs centrés ∈ [-1, 1] → score lisible 0..1.
    return max(0.0, min(1.0, (cos + 1.0) / 2.0))


class FaceIdentityStore:
    """Profils faciaux persistants (vecteurs uniquement, SQLite local)."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS face_profiles (
        name TEXT PRIMARY KEY,
        descriptor TEXT NOT NULL,
        samples INTEGER NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    );
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with closing(self._connect()) as conn:
            conn.executescript(self.SCHEMA)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def save_profile(self, name: str, descriptor: np.ndarray, samples: int) -> dict[str, Any]:
        clean = name.strip()
        if not clean:
            raise ValueError("Nom de profil vide")
        arr = np.asarray(descriptor, dtype=np.float32).reshape(-1)
        if arr.size != DESC_DIM or not np.all(np.isfinite(arr)):
            raise ValueError("Descripteur facial invalide")
        norm = float(np.linalg.norm(arr))
        if norm < 1e-6:
            raise ValueError("Descripteur facial nul")
        arr = arr / norm
        now = _now_iso()
        payload = json.dumps([round(float(v), 5) for v in arr])
        with self._lock, closing(self._connect()) as conn:
            existing = conn.execute("SELECT created_at FROM face_profiles WHERE name=?", (clean,)).fetchone()
            created = existing["created_at"] if existing else now
            conn.execute(
                "INSERT OR REPLACE INTO face_profiles (name, descriptor, samples, created_at, updated_at) "
                "VALUES (?,?,?,?,?)",
                (clean, payload, int(samples), created, now),
            )
            conn.commit()
        return {"name": clean, "samples": int(samples), "created_at": created, "updated_at": now}

    def list_profiles(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT name, samples, created_at, updated_at FROM face_profiles ORDER BY name"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_descriptor(self, name: str) -> np.ndarray | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT descriptor FROM face_profiles WHERE name=?", (name.strip(),)
            ).fetchone()
        if row is None:
            return None
        try:
            arr = np.asarray(json.loads(row["descriptor"]), dtype=np.float32)
        except Exception:
            return None
        return arr if arr.size == DESC_DIM else None

    def all_profiles(self) -> dict[str, np.ndarray]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT name, descriptor FROM face_profiles").fetchall()
        out: dict[str, np.ndarray] = {}
        for row in rows:
            try:
                arr = np.asarray(json.loads(row["descriptor"]), dtype=np.float32)
            except Exception:
                continue
            if arr.size == DESC_DIM:
                out[row["name"]] = arr
        return out

    def delete_profile(self, name: str) -> bool:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM face_profiles WHERE name=?", (name.strip(),))
            conn.commit()
            return cur.rowcount > 0

    def clear(self) -> int:
        with self._lock, closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM face_profiles")
            conn.commit()
            return int(cur.rowcount)


class FaceRecognitionService:
    """Enregistrement (plusieurs échantillons) et identification locale."""

    def __init__(
        self,
        store: FaceIdentityStore,
        settings_provider=None,
        default_threshold: float = 0.78,
    ) -> None:
        self.store = store
        self._settings_provider = settings_provider
        self._default_threshold = float(default_threshold)

    def threshold(self) -> float:
        if self._settings_provider is not None:
            try:
                cfg = self._settings_provider()
                return float(cfg.faces.match_threshold)
            except Exception:
                pass
        return self._default_threshold

    def enabled(self) -> bool:
        if self._settings_provider is not None:
            try:
                return bool(self._settings_provider().faces.recognition_enabled)
            except Exception:
                pass
        return True

    def enroll(self, name: str, descriptors: list[np.ndarray]) -> dict[str, Any]:
        valid = [np.asarray(d, dtype=np.float32) for d in descriptors if d is not None and np.asarray(d).size == DESC_DIM]
        if not valid:
            return {"ok": False, "error": "aucun_visage_exploitable", "samples": 0}
        mean = np.mean(np.stack(valid), axis=0)
        info = self.store.save_profile(name, mean, len(valid))
        return {"ok": True, **info, "profiles": self.store.list_profiles()}

    def identify(
        self, frame_bgr: np.ndarray, face: FaceDetection
    ) -> dict[str, Any]:
        desc = extract_descriptor(frame_bgr, face)
        if desc is None:
            return {"known": False, "name": None, "score": 0.0, "reason": "visage_non_exploitable"}
        if not self.enabled():
            return {"known": False, "name": None, "score": 0.0, "reason": "reconnaissance_desactivee"}
        profiles = self.store.all_profiles()
        if not profiles:
            return {"known": False, "name": None, "score": 0.0, "reason": "aucun_profil"}
        scores = {name: descriptor_similarity(desc, vec) for name, vec in profiles.items()}
        name, best = max(scores.items(), key=lambda item: item[1])
        threshold = self.threshold()
        known = best >= threshold
        return {
            "known": known,
            "name": name if known else None,
            "best_candidate": name,
            "score": round(best, 4),
            "threshold": round(threshold, 4),
            "reason": "correspondance" if known else "sous_le_seuil",
        }

    def status(self) -> dict[str, Any]:
        profiles = self.store.list_profiles()
        return {
            "enabled": self.enabled(),
            "threshold": self.threshold(),
            "profile_count": len(profiles),
            "profiles": profiles,
            "descriptor": {"kind": "apparence_locale_24x24_gradient", "dimension": DESC_DIM},
            "note": "Descripteur local léger ; ce n'est pas un modèle biométrique de pointe. Aucune image stockée.",
        }


class FaceTracker:
    """Suivi multi-visages léger (appariement par distance de centre + taille).

    Les identifiants de piste sont éphémères (mémoire vive uniquement). La
    reconnaissance individuelle est déléguée à ``FaceRecognitionService``.
    """

    def __init__(self, *, iou_min: float = 0.15, max_misses: int = 8) -> None:
        self._tracks: dict[int, dict[str, Any]] = {}
        self._next_id = 1
        self._iou_min = float(iou_min)
        self._max_misses = int(max_misses)
        self._lock = threading.Lock()

    @staticmethod
    def _iou(a: dict[str, Any], b: dict[str, Any]) -> float:
        ax0, ay0 = a["cx"] - a["width"] / 2, a["cy"] - a["height"] / 2
        ax1, ay1 = a["cx"] + a["width"] / 2, a["cy"] + a["height"] / 2
        bx0, by0 = b["cx"] - b["width"] / 2, b["cy"] - b["height"] / 2
        bx1, by1 = b["cx"] + b["width"] / 2, b["cy"] + b["height"] / 2
        ix = max(0.0, min(ax1, bx1) - max(ax0, bx0))
        iy = max(0.0, min(ay1, by1) - max(ay0, by0))
        inter = ix * iy
        union = a["width"] * a["height"] + b["width"] * b["height"] - inter
        return inter / union if union > 0 else 0.0

    def update(self, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            unmatched = set(self._tracks.keys())
            out: list[dict[str, Any]] = []
            for det in detections:
                best_id = None
                best_score = self._iou_min
                for tid in unmatched:
                    score = self._iou(self._tracks[tid], det)
                    if score > best_score:
                        best_score = score
                        best_id = tid
                if best_id is None:
                    tid = self._next_id
                    self._next_id += 1
                    self._tracks[tid] = dict(det)
                else:
                    tid = best_id
                    unmatched.discard(tid)
                    prev = self._tracks[tid]
                    self._tracks[tid] = {
                        **det,
                        "age": int(prev.get("age", 0)) + 1,
                        "misses": 0,
                    }
                entry = dict(det)
                entry["track_id"] = tid
                entry["age"] = int(self._tracks[tid].get("age", 1))
                out.append(entry)
            for tid in list(self._tracks.keys()):
                if tid not in unmatched:
                    continue
                self._tracks[tid]["misses"] = int(self._tracks[tid].get("misses", 0)) + 1
                if self._tracks[tid]["misses"] > self._max_misses:
                    del self._tracks[tid]
            return out


def analyze_faces(
    frame_bgr: np.ndarray,
    detections: list[FaceDetection],
    recognition: FaceRecognitionService | None,
    tracker: FaceTracker | None = None,
) -> list[dict[str, Any]]:
    """Transforme les détections en observations stables + identité locale."""
    raw: list[dict[str, Any]] = []
    for det in detections:
        entry: dict[str, Any] = {
            "cx": round(float(det.cx), 4),
            "cy": round(float(det.cy), 4),
            "width": round(float(det.width), 4),
            "height": round(float(det.height), 4),
            "score": round(float(det.score), 3),
            "known": False,
            "name": None,
            "identity_score": 0.0,
        }
        if recognition is not None:
            try:
                ident = recognition.identify(frame_bgr, det)
                entry.update(
                    {
                        "known": bool(ident.get("known")),
                        "name": ident.get("name"),
                        "identity_score": float(ident.get("score", 0.0)),
                        "best_candidate": ident.get("best_candidate"),
                        "identity_reason": ident.get("reason"),
                    }
                )
            except Exception:
                pass
        raw.append(entry)
    return tracker.update(raw) if tracker is not None else raw
