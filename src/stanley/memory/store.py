"""Mémoire persistante SQLite : historique de conversation et notes.

Aucune donnée ne quitte la machine : tout est stocké dans data/stanley.db.
Une connexion est ouverte par opération pour rester sûr entre threads.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    provider TEXT,
    model TEXT,
    latency_ms REAL
);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    content TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(id);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------ messages
    def add_message(
        self,
        role: str,
        content: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        latency_ms: float | None = None,
    ) -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "INSERT INTO messages (ts, role, content, provider, model, latency_ms) VALUES (?,?,?,?,?,?)",
                (_now(), role, content, provider, model, latency_ms),
            )
            conn.commit()
            return int(cur.lastrowid)

    def recent_messages(self, limit: int = 10) -> list[dict[str, Any]]:
        """Les `limit` derniers messages, du plus ancien au plus récent."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, ts, role, content, provider, model, latency_ms FROM messages ORDER BY id DESC LIMIT ?",
                (max(0, limit),),
            ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def count_messages(self) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])

    def clear_messages(self) -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM messages")
            conn.commit()
            return int(cur.rowcount)

    # --------------------------------------------------------------------- notes
    def add_note(self, content: str) -> int:
        text = content.strip()
        if not text:
            raise ValueError("Note vide")
        with closing(self._connect()) as conn:
            cur = conn.execute("INSERT INTO notes (ts, content) VALUES (?,?)", (_now(), text))
            conn.commit()
            return int(cur.lastrowid)

    def list_notes(self, limit: int = 20) -> list[dict[str, Any]]:
        """Notes les plus récentes d'abord."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT id, ts, content FROM notes ORDER BY id DESC LIMIT ?", (max(0, limit),)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_note(self, note_id: int) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM notes WHERE id = ?", (int(note_id),))
            conn.commit()
            return cur.rowcount > 0

    def delete_all_notes(self) -> int:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM notes")
            conn.commit()
            return int(cur.rowcount)

    # --------------------------------------------------------------------- stats
    def stats(self) -> dict[str, int]:
        with closing(self._connect()) as conn:
            messages = int(conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0])
            notes = int(conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
        return {"messages": messages, "notes": notes}
