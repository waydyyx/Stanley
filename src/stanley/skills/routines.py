"""Routines vocales personnalisées et recettes 3D gagnantes."""

from __future__ import annotations

import json
import re
import secrets
import threading
import unicodedata
from pathlib import Path
from typing import Any

from ..config import DATA_DIR


def _norm_phrase(text: str) -> str:
    raw = unicodedata.normalize("NFKD", (text or "").lower())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = re.sub(r"[^a-z0-9]+", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    if raw.startswith("stanley "):
        raw = raw[8:].strip()
    return raw


class RoutineStore:
    """Stocke les macros vocales et les recettes 3D (JSON local thread-safe)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else DATA_DIR / "routines.json"
        self._lock = threading.RLock()
        self._routines: list[dict[str, Any]] = []
        self._recipes: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._routines = list(data.get("routines") or [])
                self._recipes = list(data.get("recipes_3d") or [])
        except Exception:
            self._routines = []
            self._recipes = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"routines": self._routines, "recipes_3d": self._recipes}
        self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # -------------------------------------------------------------- routines
    def list_routines(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._routines]

    def save_routine(self, trigger: str, steps: list[str], *, name: str | None = None) -> dict[str, Any]:
        norm = _norm_phrase(trigger)
        clean_steps = [str(s).strip() for s in steps if str(s).strip()][:8]
        if not norm or not clean_steps:
            raise ValueError("routine_invalide")
        with self._lock:
            for existing in self._routines:
                if existing.get("norm_trigger") == norm:
                    existing["trigger"] = trigger.strip()
                    existing["name"] = (name or trigger).strip()
                    existing["steps"] = clean_steps
                    self._save()
                    return dict(existing)
            entry = {
                "id": f"rt-{secrets.token_hex(4)}",
                "name": (name or trigger).strip(),
                "trigger": trigger.strip(),
                "norm_trigger": norm,
                "steps": clean_steps,
            }
            self._routines.append(entry)
            self._save()
            return dict(entry)

    def delete_routine(self, routine_id: str) -> bool:
        with self._lock:
            before = len(self._routines)
            self._routines = [r for r in self._routines if r.get("id") != routine_id]
            if len(self._routines) != before:
                self._save()
                return True
            return False

    def match_routine(self, text: str) -> dict[str, Any] | None:
        norm = _norm_phrase(text)
        if not norm:
            return None
        with self._lock:
            for r in self._routines:
                if r.get("norm_trigger") == norm:
                    return dict(r)
        return None

    # ------------------------------------------------------------ recettes 3D
    def list_recipes(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._recipes]

    def save_recipe(
        self,
        name: str,
        english_prompt: str,
        *,
        scale: float = 1.0,
        color: str | None = None,
        lighting: str | None = None,
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()
        clean_prompt = (english_prompt or "").strip()
        if not clean_name or not clean_prompt:
            raise ValueError("recette_invalide")
        norm = _norm_phrase(clean_name)
        with self._lock:
            for existing in self._recipes:
                if existing.get("norm_name") == norm:
                    existing.update(
                        {
                            "name": clean_name,
                            "english_prompt": clean_prompt,
                            "scale": float(scale),
                            "color": color,
                            "lighting": lighting,
                        }
                    )
                    self._save()
                    return dict(existing)
            entry = {
                "id": f"rc-{secrets.token_hex(4)}",
                "name": clean_name,
                "norm_name": norm,
                "english_prompt": clean_prompt,
                "scale": float(scale),
                "color": color,
                "lighting": lighting,
            }
            self._recipes.append(entry)
            self._save()
            return dict(entry)

    def delete_recipe(self, recipe_id: str) -> bool:
        with self._lock:
            before = len(self._recipes)
            self._recipes = [r for r in self._recipes if r.get("id") != recipe_id]
            if len(self._recipes) != before:
                self._save()
                return True
            return False

    def find_recipe(self, query: str) -> dict[str, Any] | None:
        norm_q = _norm_phrase(query)
        if not norm_q:
            return None
        with self._lock:
            for r in self._recipes:
                rname = str(r.get("norm_name") or "")
                if rname and rname in norm_q:
                    return dict(r)
        return None
