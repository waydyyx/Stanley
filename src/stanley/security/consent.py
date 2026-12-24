"""Consentements explicites persistés (sans aucun secret ni contenu personnel)."""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ConsentError(PermissionError):
    pass


class ConsentManager:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def _load(self) -> dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def grant(self, scope: str, detail: str = "") -> dict[str, Any]:
        key = str(scope).strip()
        if not key:
            raise ConsentError("consentement_sans_portee")
        with self._lock:
            data = self._load()
            record = {
                "granted": True,
                "detail": str(detail)[:240],
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            data[key] = record
            self._save(data)
            return {"scope": key, **record}

    def revoke(self, scope: str) -> bool:
        with self._lock:
            data = self._load()
            existed = scope in data
            data.pop(scope, None)
            self._save(data)
            return existed

    def is_granted(self, scope: str) -> bool:
        return bool(self._load().get(scope, {}).get("granted"))

    def require(self, scope: str) -> None:
        if not self.is_granted(scope):
            raise ConsentError(f"consentement_requis:{scope}")

    def status(self) -> dict[str, Any]:
        data = self._load()
        return {"scopes": {k: v for k, v in data.items() if isinstance(v, dict)}}
