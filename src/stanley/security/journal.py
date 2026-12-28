"""Journal local des actions, sans contenu sensible."""

from __future__ import annotations

import contextlib
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ActionJournal:
    """Journalise uniquement action, résultat, horodatage et métadonnées sûres."""

    SAFE_META_KEYS = {"app", "site", "id", "mode", "ok", "count", "target_kind", "duration_s"}

    def __init__(self, path: Path, *, max_entries: int = 500) -> None:
        self.path = path
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS action_journal ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, action TEXT NOT NULL, "
                "outcome TEXT NOT NULL, metadata TEXT NOT NULL DEFAULT '{}')"
            )

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def log(self, action: str, *, outcome: str = "ok", metadata: dict[str, Any] | None = None) -> None:
        safe = {k: v for k, v in (metadata or {}).items() if k in self.SAFE_META_KEYS and isinstance(v, (str, int, float, bool))}
        if isinstance(safe.get("app"), str):
            safe["app"] = safe["app"][:60]
        if isinstance(safe.get("site"), str):
            safe["site"] = safe["site"][:120]
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO action_journal(ts, action, outcome, metadata) VALUES (?, ?, ?, ?)",
                (
                    datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    str(action)[:120],
                    str(outcome)[:40],
                    __import__("json").dumps(safe, ensure_ascii=False),
                ),
            )
            conn.execute(
                "DELETE FROM action_journal WHERE id NOT IN "
                "(SELECT id FROM action_journal ORDER BY id DESC LIMIT ?)",
                (self.max_entries,),
            )

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        n = max(1, min(500, int(limit)))
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, ts, action, outcome, metadata FROM action_journal ORDER BY id DESC LIMIT ?", (n,)
            ).fetchall()
        out = []
        for row in rows:
            try:
                meta = __import__("json").loads(row["metadata"] or "{}")
            except Exception:
                meta = {}
            out.append({"id": row["id"], "ts": row["ts"], "action": row["action"], "outcome": row["outcome"], "metadata": meta})
        return out

    def clear(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM action_journal")
