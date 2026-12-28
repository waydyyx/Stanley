"""Lexique vocal auto-apprenant (vocabulaire Whisper + corrections post-STT)."""

from __future__ import annotations

import json
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from ..config import DATA_DIR

_DEFAULT_VOCAB = ["Stanley", "TRELLIS", "ComfyUI", "worktree", "rollback"]
_MAX_PROMPT_CHARS = 600


class VoiceLexicon:
    """Enrichit le décodage Whisper et corrige les expressions sans recharger le modèle."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else DATA_DIR / "voice_lexicon.json"
        self._lock = threading.RLock()
        self._vocabulary: list[str] = list(_DEFAULT_VOCAB)
        self._replacements: dict[str, str] = {}
        # Transcriptions récentes conservées uniquement en RAM (jamais écrites sur disque).
        self._recent: deque[dict[str, Any]] = deque(maxlen=15)
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                vocab = [str(w).strip() for w in (data.get("vocabulary") or []) if str(w).strip()]
                if vocab:
                    self._vocabulary = vocab
                repl = data.get("replacements") or {}
                if isinstance(repl, dict):
                    self._replacements = {
                        str(k).strip(): str(v).strip()
                        for k, v in repl.items()
                        if str(k).strip() and str(v).strip()
                    }
        except Exception:
            pass

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"vocabulary": self._vocabulary, "replacements": self._replacements}
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def add_word(self, word: str) -> list[str]:
        clean = " ".join((word or "").strip().split())
        if len(clean) < 2:
            raise ValueError("mot_invalide")
        with self._lock:
            if all(w.lower() != clean.lower() for w in self._vocabulary):
                self._vocabulary.append(clean)
                self._save()
            return list(self._vocabulary)

    def remove_word(self, word: str) -> list[str]:
        target = (word or "").strip().lower()
        with self._lock:
            self._vocabulary = [w for w in self._vocabulary if w.lower() != target]
            self._save()
            return list(self._vocabulary)

    def set_replacement(self, heard: str, meant: str) -> dict[str, str]:
        src = " ".join((heard or "").strip().split())
        dst = " ".join((meant or "").strip().split())
        if not src or not dst or src.lower() == dst.lower():
            raise ValueError("remplacement_invalide")
        with self._lock:
            existing_key = next((k for k in self._replacements if k.lower() == src.lower()), None)
            if existing_key is not None and existing_key != src:
                self._replacements.pop(existing_key, None)
            self._replacements[src] = dst
            # Ajoute aussi le mot cible au vocabulaire Whisper si court.
            if len(dst.split()) <= 3 and all(w.lower() != dst.lower() for w in self._vocabulary):
                self._vocabulary.append(dst)
            self._save()
            return dict(self._replacements)

    def remove_replacement(self, heard: str) -> dict[str, str]:
        target = (heard or "").strip().lower()
        with self._lock:
            keys = [k for k in self._replacements if k.lower() == target]
            for key in keys:
                self._replacements.pop(key, None)
            self._save()
            return dict(self._replacements)

    def build_whisper_prompt(self, base_vocab: str = "") -> str:
        with self._lock:
            items: list[str] = []
            seen: set[str] = set()
            for raw in base_vocab.split(","):
                tok = raw.strip()
                if tok and tok.lower() not in seen:
                    seen.add(tok.lower())
                    items.append(tok)
            for word in self._vocabulary:
                tok = word.strip()
                if tok and tok.lower() not in seen:
                    seen.add(tok.lower())
                    items.append(tok)
        joined = ", ".join(items)
        if len(joined) > _MAX_PROMPT_CHARS:
            joined = joined[:_MAX_PROMPT_CHARS].rsplit(",", 1)[0].strip()
        return joined

    def apply_corrections(self, text: str) -> tuple[str, list[dict[str, str]]]:
        raw = text or ""
        if not raw.strip():
            return raw, []
        with self._lock:
            pairs = sorted(self._replacements.items(), key=lambda kv: -len(kv[0]))
        out = raw
        applied: list[dict[str, str]] = []
        for heard, meant in pairs:
            rx = re.compile(r"(?<!\w)" + re.escape(heard) + r"(?!\w)", re.I)
            new_out, count = rx.subn(lambda _m, rep=meant: rep, out)
            if count > 0:
                out = new_out
                applied.append({"heard": heard, "meant": meant})
        return out, applied

    def record_transcript(self, raw_text: str, corrected_text: str, confidence: float = 1.0) -> None:
        raw = (raw_text or "").strip()
        if not raw:
            return
        with self._lock:
            self._recent.appendleft(
                {
                    "ts": round(time.time(), 1),
                    "raw": raw,
                    "corrected": (corrected_text or raw).strip(),
                    "confidence": round(float(confidence), 3),
                }
            )

    def last_raw_transcript(self, *, exclude: str = "") -> str | None:
        ex = (exclude or "").strip().lower()
        with self._lock:
            for item in self._recent:
                raw = str(item.get("raw") or "").strip()
                corr = str(item.get("corrected") or "").strip()
                if not raw:
                    continue
                if ex and (raw.lower() == ex or corr.lower() == ex):
                    continue
                return raw
            return None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "vocabulary": list(self._vocabulary),
                "replacements": dict(self._replacements),
                "recent_transcripts": [dict(item) for item in self._recent],
            }
