"""Mémoire longue locale : préférences, projets et habitudes, sans secret."""

from __future__ import annotations

import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class LongMemoryError(RuntimeError):
    pass


_SENSITIVE_RE = re.compile(
    r"\b(mot de passe|password|passwd|token|api[ _-]?key|cl[ée] (?:api|priv[ée]e|secr[èe]te)|"
    r"secret|carte bancaire|iban|bic|code cvv|cvv|num[ée]ro de s[ée]curit[ée] sociale|"
    r"identifiant bancaire|pin|phrase de r[ée]cup[ée]ration)\b",
    re.I,
)


def looks_sensitive(text: str) -> bool:
    return bool(_SENSITIVE_RE.search(text or ""))


class LongTermMemory:
    """Table SQLite dédiée ; effaçable et modifiable par l'utilisateur."""

    def __init__(self, path: Path, *, max_items: int = 300) -> None:
        self.path = path
        self.max_items = max(10, int(max_items))
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS long_memory ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, updated_at TEXT NOT NULL, "
                "category TEXT NOT NULL, content TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '', "
                "source TEXT NOT NULL DEFAULT 'user')"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "ts": row["ts"],
            "updated_at": row["updated_at"],
            "category": row["category"],
            "content": row["content"],
            "tags": [t for t in (row["tags"] or "").split(",") if t],
            "source": row["source"],
        }

    def remember(
        self,
        content: str,
        *,
        category: str = "preference",
        tags: list[str] | None = None,
        allow_sensitive: bool = False,
        explicit_sensitive: bool = False,
    ) -> dict[str, Any]:
        text = " ".join((content or "").split()).strip()
        if not text:
            raise LongMemoryError("souvenir_vide")
        if len(text) > 500:
            raise LongMemoryError("souvenir_trop_long")
        if looks_sensitive(text) and not (allow_sensitive and explicit_sensitive):
            raise LongMemoryError("donnee_sensible_refusee")
        cat = (category or "preference").strip().lower()[:30]
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        tag_csv = ",".join(t.strip().lower()[:24] for t in (tags or []) if t.strip())[:200]
        with self._lock, self._connect() as conn:
            existing = conn.execute("SELECT id FROM long_memory WHERE lower(content)=lower(?)", (text,)).fetchone()
            if existing:
                conn.execute("UPDATE long_memory SET updated_at=?, category=?, tags=? WHERE id=?", (now, cat, tag_csv, existing["id"]))
                oid = existing["id"]
            else:
                count = conn.execute("SELECT COUNT(*) FROM long_memory").fetchone()[0]
                if count >= self.max_items:
                    raise LongMemoryError("limite_memoire_atteinte")
                cur = conn.execute(
                    "INSERT INTO long_memory(ts, updated_at, category, content, tags, source) VALUES (?,?,?,?,?,?)",
                    (now, now, cat, text, tag_csv, "user"),
                )
                oid = cur.lastrowid
            row = conn.execute("SELECT * FROM long_memory WHERE id=?", (oid,)).fetchone()
        return self._row(row)

    def list_memories(self, *, category: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if category:
                rows = conn.execute(
                    "SELECT * FROM long_memory WHERE category=? ORDER BY updated_at DESC LIMIT ?",
                    (category.strip().lower(), max(1, min(500, limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM long_memory ORDER BY updated_at DESC LIMIT ?", (max(1, min(500, limit)),)
                ).fetchall()
        return [self._row(r) for r in rows]

    def search(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        terms = [t for t in re.findall(r"[\wÀ-ÿ'-]+", (query or "").lower()) if len(t) > 1]
        if not terms:
            return self.list_memories(limit=limit)
        rows = self.list_memories(limit=500)
        scored = []
        for item in rows:
            hay = f"{item['content']} {item['category']} {' '.join(item['tags'])}".lower()
            score = sum(1 for t in terms if t in hay)
            if score:
                scored.append((score, item))
        scored.sort(key=lambda pair: (-pair[0], pair[1]["updated_at"]), reverse=False)
        return [item for _, item in scored[: max(1, limit)]]

    def update(self, memory_id: int, content: str) -> dict[str, Any]:
        text = " ".join((content or "").split()).strip()
        if not text:
            raise LongMemoryError("souvenir_vide")
        if looks_sensitive(text):
            raise LongMemoryError("donnee_sensible_refusee")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            cur = conn.execute("UPDATE long_memory SET content=?, updated_at=? WHERE id=?", (text[:500], now, int(memory_id)))
            if cur.rowcount == 0:
                raise LongMemoryError("souvenir_introuvable")
            row = conn.execute("SELECT * FROM long_memory WHERE id=?", (int(memory_id),)).fetchone()
        return self._row(row)

    def forget(self, *, memory_id: int | None = None, query: str | None = None) -> int:
        with self._lock, self._connect() as conn:
            if memory_id is not None:
                cur = conn.execute("DELETE FROM long_memory WHERE id=?", (int(memory_id),))
                return cur.rowcount
            if query:
                ids = [m["id"] for m in self.search(query, limit=100)]
                if not ids:
                    return 0
                marks = ",".join("?" for _ in ids)
                cur = conn.execute(f"DELETE FROM long_memory WHERE id IN ({marks})", ids)
                return cur.rowcount
        raise LongMemoryError("cible_oubli_manquante")

    def clear(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM long_memory")
            return cur.rowcount

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM long_memory").fetchone()[0])
