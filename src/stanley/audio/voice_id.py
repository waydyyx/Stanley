"""Empreinte vocale locale de confort : jamais une sécurité.

Les caractéristiques sont des statistiques spectrales agrégées (aucun audio
conservé). L'utilisateur peut effacer son empreinte à tout moment.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import Settings, VoiceIDSettings
from ..security.consent import ConsentManager
from ..security.journal import ActionJournal


class VoiceIDError(RuntimeError):
    pass


def extract_voiceprint(samples: np.ndarray, rate: int = 16000) -> np.ndarray:
    """Vecteur spectral normalisé (bandes de magnitude, moyenne/écart-type)."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size < max(256, int(rate * 0.2)):
        raise VoiceIDError("echantillon_vocal_trop_court")
    audio = audio - float(audio.mean())
    peak = float(np.abs(audio).max())
    if peak <= 1e-6:
        raise VoiceIDError("echantillon_vocal_silencieux")
    audio = audio / peak
    frame = 512
    hop = 256
    if audio.size < frame:
        audio = np.pad(audio, (0, frame - audio.size))
    count = 1 + (audio.size - frame) // hop
    window = np.hanning(frame).astype(np.float32)
    energies: list[np.ndarray] = []
    for idx in range(min(count, 200)):
        chunk = audio[idx * hop : idx * hop + frame] * window
        spec = np.abs(np.fft.rfft(chunk)) ** 2
        bands = np.array_split(spec[1:], 16)
        energies.append(np.array([float(b.mean()) for b in bands], dtype=np.float32))
    matrix = np.stack(energies)
    matrix = np.log1p(matrix * 100.0)
    matrix = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-6)
    feats = np.concatenate([matrix.mean(axis=0), matrix.std(axis=0), [float(matrix.shape[0]) / 200.0]])
    feats = feats.astype(np.float32)
    return feats


@dataclass
class VoiceIDMatch:
    known: bool
    name: str | None
    score: float
    action: str  # "allow" | "guest" | "keyboard"

    def to_dict(self) -> dict[str, Any]:
        return {"known": self.known, "name": self.name, "score": round(self.score, 3), "action": self.action}


class VoiceIdentityService:
    def __init__(
        self,
        path: Path,
        settings_provider: Callable[[], Settings],
        consent: ConsentManager,
        journal: ActionJournal,
    ) -> None:
        self.path = path
        self.settings_provider = settings_provider
        self.consent = consent
        self.journal = journal
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS voiceprints ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, "
                "vector BLOB NOT NULL, samples INTEGER NOT NULL DEFAULT 0, updated_at TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _cfg(self) -> VoiceIDSettings:
        return self.settings_provider().voice_id

    def status(self) -> dict[str, Any]:
        cfg = self._cfg()
        with self._connect() as conn:
            names = [r["name"] for r in conn.execute("SELECT name FROM voiceprints ORDER BY name").fetchall()]
        return {
            "enabled": cfg.enabled,
            "enrolled": names,
            "consent_granted": self.consent.is_granted("voice_id"),
            "threshold": cfg.match_threshold,
            "guest_mode": cfg.guest_mode,
            "comfort_only": True,
            "note": "Reconnaissance de confort, jamais une sécurité ; aucune donnée audio conservée.",
        }

    def enroll(self, name: str, samples: list[np.ndarray], rate: int = 16000, *, consent_confirmed: bool = False) -> dict[str, Any]:
        cfg = self._cfg()
        if not cfg.enabled:
            raise VoiceIDError("voice_id_desactive")
        if not (self.consent.is_granted("voice_id") or consent_confirmed):
            raise VoiceIDError("consentement_requis:voice_id")
        if consent_confirmed and not self.consent.is_granted("voice_id"):
            self.consent.grant("voice_id", "empreinte vocale locale de confort")
        label = " ".join((name or "").split()).strip()[:60]
        if not label:
            raise VoiceIDError("nom_requis")
        if len(samples) < max(2, cfg.enroll_samples):
            raise VoiceIDError("echantillons_insuffisants")
        vectors = [extract_voiceprint(s, rate) for s in samples[: max(2, cfg.enroll_samples)]]
        centroid = np.mean(vectors, axis=0).astype(np.float32)
        centroid = centroid / (np.linalg.norm(centroid) + 1e-6)
        from datetime import datetime, timezone

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT id FROM voiceprints WHERE name=?", (label,)).fetchone()
            if row:
                conn.execute(
                    "UPDATE voiceprints SET vector=?, samples=?, updated_at=? WHERE id=?",
                    (centroid.tobytes(), len(vectors), now, row["id"]),
                )
            else:
                conn.execute(
                    "INSERT INTO voiceprints(name, vector, samples, updated_at) VALUES (?,?,?,?)",
                    (label, centroid.tobytes(), len(vectors), now),
                )
        self.journal.log("voiceid_enroll", metadata={"samples": len(vectors)})
        return {"ok": True, "name": label, "samples": len(vectors)}

    def _best(self, vector: np.ndarray) -> tuple[str | None, float]:
        vec = vector / (np.linalg.norm(vector) + 1e-6)
        best_name: str | None = None
        best_score = -1.0
        with self._connect() as conn:
            rows = conn.execute("SELECT name, vector FROM voiceprints").fetchall()
        for row in rows:
            stored = np.frombuffer(row["vector"], dtype=np.float32)
            if stored.shape != vec.shape:
                continue
            denom = float(np.linalg.norm(stored) * np.linalg.norm(vec)) + 1e-6
            score = float(np.dot(stored, vec) / denom)
            if score > best_score:
                best_name, best_score = row["name"], score
        return best_name, max(-1.0, best_score)

    def identify(self, samples: np.ndarray, rate: int = 16000) -> VoiceIDMatch:
        cfg = self._cfg()
        if not cfg.enabled:
            raise VoiceIDError("voice_id_desactive")
        if not self.consent.is_granted("voice_id"):
            raise VoiceIDError("consentement_requis:voice_id")
        vector = extract_voiceprint(samples, rate)
        name, score = self._best(vector)
        if name and score >= cfg.match_threshold:
            self.journal.log("voiceid_match", metadata={"known": True})
            return VoiceIDMatch(True, name, score, "allow")
        self.journal.log("voiceid_unknown", metadata={"known": False})
        action = "guest" if cfg.guest_mode else "keyboard"
        return VoiceIDMatch(False, None, score, action)

    def forget(self, name: str | None = None) -> int:
        if not self._cfg().enabled and not (name or "").strip():
            raise VoiceIDError("voice_id_desactive")
        with self._lock, self._connect() as conn:
            if name and name.strip():
                cur = conn.execute("DELETE FROM voiceprints WHERE name=?", (name.strip(),))
            else:
                cur = conn.execute("DELETE FROM voiceprints")
            removed = cur.rowcount
        self.journal.log("voiceid_forget", metadata={"count": removed})
        return removed

    def revoke_consent(self) -> None:
        self.consent.revoke("voice_id")
