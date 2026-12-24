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
    content TEXT NOT NULL,
    folder TEXT NOT NULL DEFAULT 'Général',
    tags TEXT NOT NULL DEFAULT '',
    favorite INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_messages_ts ON messages(id);
"""

_NOTE_MIGRATIONS = {
    "folder": "ALTER TABLE notes ADD COLUMN folder TEXT NOT NULL DEFAULT 'Général'",
    "tags": "ALTER TABLE notes ADD COLUMN tags TEXT NOT NULL DEFAULT ''",
    "favorite": "ALTER TABLE notes ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0",
    "updated_at": "ALTER TABLE notes ADD COLUMN updated_at TEXT",
}

DEFAULT_FOLDER = "Général"
MAX_NOTE_LEN = 8000


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(notes)").fetchall()}
            for name, sql in _NOTE_MIGRATIONS.items():
                if name not in cols:
                    conn.execute(sql)
            conn.execute("UPDATE notes SET updated_at = ts WHERE updated_at IS NULL")
            conn.execute("UPDATE notes SET folder = ? WHERE folder IS NULL OR TRIM(folder) = ''", (DEFAULT_FOLDER,))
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
    @staticmethod
    def _note_row(row: sqlite3.Row) -> dict[str, Any]:
        out = dict(row)
        out["favorite"] = bool(out.get("favorite"))
        out["tags"] = [t for t in str(out.get("tags") or "").split(",") if t.strip()]
        out.setdefault("folder", DEFAULT_FOLDER)
        out.setdefault("updated_at", out.get("ts"))
        return out

    def add_note(
        self, content: str, *, folder: str = DEFAULT_FOLDER, tags: str | list[str] = ""
    ) -> int:
        text = content.strip()[:MAX_NOTE_LEN]
        if not text:
            raise ValueError("Note vide")
        folder_clean = (folder or DEFAULT_FOLDER).strip()[:60] or DEFAULT_FOLDER
        if isinstance(tags, (list, tuple)):
            tags_clean = ",".join(str(t).strip() for t in tags if str(t).strip())[:200]
        else:
            tags_clean = ",".join(t.strip() for t in str(tags or "").split(",") if t.strip())[:200]
        now = _now()
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "INSERT INTO notes (ts, content, folder, tags, favorite, updated_at) VALUES (?,?,?,?,0,?)",
                (now, text, folder_clean, tags_clean, now),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_notes(
        self,
        limit: int = 20,
        *,
        folder: str | None = None,
        favorite: bool | None = None,
        query: str | None = None,
        extended: bool = False,
    ) -> list[dict[str, Any]]:
        """Notes les plus récentes d'abord, filtres optionnels.

        ``extended=False`` conserve l'ancien format minimal (id, ts, content)
        pour compatibilité ; l'UI et les nouvelles fonctions passent True.
        """
        want_extended = bool(extended or folder is not None or favorite is not None or query)
        clauses: list[str] = []
        params: list[Any] = []
        if folder is not None and folder.strip() and folder.strip() != "*":
            clauses.append("LOWER(folder) = LOWER(?)")
            params.append(folder.strip())
        if favorite is not None:
            clauses.append("favorite = ?")
            params.append(1 if favorite else 0)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        cols = "id, ts, content, folder, tags, favorite, updated_at" if want_extended else "id, ts, content"
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT {cols} FROM notes {where} ORDER BY id DESC LIMIT ?",
                (*params, max(0, int(limit))),
            ).fetchall()
        if not want_extended:
            return [dict(r) for r in rows]
        notes = [self._note_row(r) for r in rows]
        if query and query.strip():
            notes = self.search_notes(query, notes=notes, limit=limit)
        return notes

    def get_note(self, note_id: int) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT id, ts, content, folder, tags, favorite, updated_at FROM notes WHERE id = ?",
                (int(note_id),),
            ).fetchone()
        return self._note_row(row) if row else None

    def update_note(
        self,
        note_id: int,
        *,
        content: str | None = None,
        folder: str | None = None,
        tags: str | list[str] | None = None,
        favorite: bool | None = None,
    ) -> dict[str, Any] | None:
        fields: list[str] = []
        params: list[Any] = []
        if content is not None:
            text = content.strip()[:MAX_NOTE_LEN]
            if not text:
                raise ValueError("Note vide")
            fields.append("content = ?")
            params.append(text)
        if folder is not None:
            fields.append("folder = ?")
            params.append(folder.strip()[:60] or DEFAULT_FOLDER)
        if tags is not None:
            if isinstance(tags, (list, tuple)):
                clean = ",".join(str(t).strip() for t in tags if str(t).strip())[:200]
            else:
                clean = ",".join(t.strip() for t in str(tags).split(",") if t.strip())[:200]
            fields.append("tags = ?")
            params.append(clean)
        if favorite is not None:
            fields.append("favorite = ?")
            params.append(1 if favorite else 0)
        if not fields:
            return self.get_note(note_id)
        fields.append("updated_at = ?")
        params.append(_now())
        params.append(int(note_id))
        with closing(self._connect()) as conn:
            cur = conn.execute(f"UPDATE notes SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()
            if cur.rowcount <= 0:
                return None
        return self.get_note(note_id)

    def set_note_favorite(self, note_id: int, favorite: bool) -> dict[str, Any] | None:
        return self.update_note(note_id, favorite=bool(favorite))

    def move_note(self, note_id: int, folder: str) -> dict[str, Any] | None:
        return self.update_note(note_id, folder=folder)

    @staticmethod
    def _tokens(text: str) -> list[str]:
        import re as _re
        import unicodedata as _ud

        raw = _ud.normalize("NFKD", str(text or "").lower())
        raw = "".join(ch for ch in raw if not _ud.combining(ch))
        return [t for t in _re.findall(r"[a-z0-9]+", raw) if len(t) > 1]

    def search_notes(
        self, query: str, *, notes: list[dict[str, Any]] | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        """Recherche locale classée (mots exacts, préfixes, recouvrement)."""
        tokens = self._tokens(query)
        if not tokens:
            return (notes if notes is not None else self.list_notes(limit, extended=True))[:limit]
        if notes is None:
            notes = self.list_notes(500, extended=True)
        scored: list[tuple[float, int, dict[str, Any]]] = []
        for note in notes:
            content = str(note.get("content", ""))
            hay_tokens = self._tokens(f"{content} {note.get('folder', '')} {' '.join(note.get('tags', []))}")
            norm_text = " ".join(hay_tokens)
            score = 0.0
            for tok in tokens:
                if tok in hay_tokens:
                    score += 2.0
                elif any(h.startswith(tok) or tok.startswith(h) for h in hay_tokens):
                    score += 1.0
                elif tok in norm_text:
                    score += 0.5
            if score > 0:
                score += (1.0 if note.get("favorite") else 0.0)
                scored.append((score, int(note.get("id", 0)), note))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [note for _, _, note in scored[: max(1, int(limit))]]

    def list_folders(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT folder, COUNT(*) AS count FROM notes GROUP BY folder ORDER BY folder"
            ).fetchall()
        return [{"name": r["folder"], "count": int(r["count"])} for r in rows]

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
