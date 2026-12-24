"""Mémoire visuelle structurée de Stanley (SQLite + session RAM).

Aucune image n'est stockée : uniquement des objets nommés, descriptions,
positions approximatives dans l'image, dernière position caméra connue,
horodatages, confiance et informations fournies par l'utilisateur.

Trois niveaux :
- mémoire persistante ``visual_objects`` (informations utiles) ;
- historique récent ``visual_observations`` (borné, léger) ;
- mémoire temporaire de session en RAM (``recent_session``).
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
import unicodedata
from collections import deque
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

_EPHEMERAL = {"personne", "main", "mains", "visage", "humain", "moi", "utilisateur"}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _norm(value: str) -> str:
    raw = unicodedata.normalize("NFKD", (value or "").lower())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = re.sub(r"[^a-z0-9]+", " ", raw)
    return re.sub(r"\s+", " ", raw).strip()


@dataclass
class VisualObject:
    id: int
    name: str
    description: str
    location: str
    cx: float | None
    cy: float | None
    confidence: float
    user_info: str
    source: str
    first_seen: str
    last_seen: str
    seen_count: int
    last_pan: float | None = None
    last_tilt: float | None = None
    last_zoom: float | None = None
    last_checked: str | None = None
    missed_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def age_s(self, now: float | None = None) -> float | None:
        try:
            return max(0.0, (now or time.time()) - datetime.fromisoformat(self.last_seen).timestamp())
        except Exception:
            return None


class VisualMemory:
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS visual_objects (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        name_norm TEXT NOT NULL UNIQUE,
        description TEXT NOT NULL DEFAULT '',
        location TEXT NOT NULL DEFAULT '',
        cx REAL,
        cy REAL,
        confidence REAL NOT NULL DEFAULT 0.5,
        user_info TEXT NOT NULL DEFAULT '',
        source TEXT NOT NULL DEFAULT 'agent',
        first_seen TEXT NOT NULL,
        last_seen TEXT NOT NULL,
        seen_count INTEGER NOT NULL DEFAULT 1,
        last_pan REAL,
        last_tilt REAL,
        last_zoom REAL,
        last_checked TEXT,
        missed_count INTEGER NOT NULL DEFAULT 0
    );
    CREATE TABLE IF NOT EXISTS visual_observations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        object_name TEXT NOT NULL,
        cx REAL,
        cy REAL,
        confidence REAL NOT NULL DEFAULT 0.5,
        source TEXT NOT NULL DEFAULT 'vision',
        pan REAL,
        tilt REAL,
        ts TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_visual_obs_id ON visual_observations(id);
    """

    def __init__(self, path: str | Path, *, session_limit: int = 50, history_limit: int = 200) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._session: deque[dict[str, Any]] = deque(maxlen=session_limit)
        self._session_objects: dict[str, dict[str, Any]] = {}
        self._history_limit = max(10, history_limit)
        with closing(self._connect()) as conn:
            conn.executescript(self.SCHEMA)
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _entry_to_obj(entry: dict[str, Any]) -> VisualObject:
        ts = str(entry.get("ts") or _now_iso())
        return VisualObject(
            id=0,
            name=str(entry.get("name", "")),
            description=str(entry.get("description", "")),
            location=str(entry.get("location", "")),
            cx=entry.get("cx"),
            cy=entry.get("cy"),
            confidence=float(entry.get("confidence", 0.5) or 0.5),
            user_info=str(entry.get("user_info", "")),
            source=str(entry.get("source", "session")),
            first_seen=ts,
            last_seen=ts,
            seen_count=1,
            last_pan=entry.get("pan"),
            last_tilt=entry.get("tilt"),
            last_zoom=entry.get("zoom"),
        )

    @staticmethod
    def _row_to_obj(row: sqlite3.Row) -> VisualObject:
        return VisualObject(
            id=int(row["id"]),
            name=row["name"],
            description=row["description"],
            location=row["location"],
            cx=row["cx"],
            cy=row["cy"],
            confidence=float(row["confidence"]),
            user_info=row["user_info"],
            source=row["source"],
            first_seen=row["first_seen"],
            last_seen=row["last_seen"],
            seen_count=int(row["seen_count"]),
            last_pan=row["last_pan"],
            last_tilt=row["last_tilt"],
            last_zoom=row["last_zoom"],
            last_checked=row["last_checked"],
            missed_count=int(row["missed_count"]),
        )

    def _find_exact(self, conn: sqlite3.Connection, name: str) -> sqlite3.Row | None:
        return conn.execute(
            "SELECT * FROM visual_objects WHERE name_norm = ?", (_norm(name),)
        ).fetchone()

    # -------------------------------------------------------------- écriture
    def remember(
        self,
        name: str,
        *,
        description: str = "",
        location: str = "",
        cx: float | None = None,
        cy: float | None = None,
        confidence: float = 0.5,
        user_info: str = "",
        source: str = "agent",
        pan: float | None = None,
        tilt: float | None = None,
        zoom: float | None = None,
        persistent: bool = True,
    ) -> VisualObject:
        name = (name or "").strip()[:120]
        if not name:
            raise ValueError("nom d'objet vide")
        cx = None if cx is None else max(0.0, min(1.0, float(cx)))
        cy = None if cy is None else max(0.0, min(1.0, float(cy)))
        confidence = max(0.0, min(1.0, float(confidence)))
        now = _now_iso()
        entry = {
            "name": name,
            "description": description.strip(),
            "location": location.strip(),
            "cx": cx,
            "cy": cy,
            "confidence": confidence,
            "user_info": user_info.strip(),
            "source": source,
            "pan": pan,
            "tilt": tilt,
            "zoom": zoom,
            "ts": now,
        }
        if not persistent:
            with self._lock:
                self._session_objects[_norm(name)] = entry
            obj = VisualObject(
                id=0, name=name, description=description, location=location, cx=cx, cy=cy,
                confidence=confidence, user_info=user_info, source=source,
                first_seen=now, last_seen=now, seen_count=1,
                last_pan=pan, last_tilt=tilt, last_zoom=zoom,
            )
            return obj
        with self._lock, closing(self._connect()) as conn:
            row = self._find_exact(conn, name)
            if row is None:
                cur = conn.execute(
                    """INSERT INTO visual_objects
                    (name, name_norm, description, location, cx, cy, confidence, user_info,
                     source, first_seen, last_seen, seen_count, last_pan, last_tilt, last_zoom)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)""",
                    (name, _norm(name), entry["description"], entry["location"], cx, cy,
                     confidence, entry["user_info"], source, now, now, pan, tilt, zoom),
                )
                object_id = int(cur.lastrowid)
                row = conn.execute("SELECT * FROM visual_objects WHERE id = ?", (object_id,)).fetchone()
            else:
                # Les champs vides ne doivent pas effacer une information déjà connue.
                desc = entry["description"] or row["description"]
                loc = entry["location"] or row["location"]
                info = entry["user_info"] or row["user_info"]
                new_name = name if len(_norm(name)) >= len(row["name_norm"]) else row["name"]
                conn.execute(
                    """UPDATE visual_objects SET
                        name=?, description=?, location=?, cx=COALESCE(?, cx), cy=COALESCE(?, cy),
                        confidence=?, user_info=?, source=?, last_seen=?, seen_count=seen_count+1,
                        last_pan=COALESCE(?, last_pan), last_tilt=COALESCE(?, last_tilt),
                        last_zoom=COALESCE(?, last_zoom)
                       WHERE id=?""",
                    (new_name, desc, loc, cx, cy, max(confidence, float(row["confidence"]))
                     if source != "user" else confidence,
                     info, source, now, pan, tilt, zoom, row["id"]),
                )
                row = conn.execute("SELECT * FROM visual_objects WHERE id = ?", (row["id"],)).fetchone()
            conn.execute(
                """INSERT INTO visual_observations (object_name, cx, cy, confidence, source, pan, tilt, ts)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (name, cx, cy, confidence, source, pan, tilt, now),
            )
            conn.execute(
                "DELETE FROM visual_observations WHERE id NOT IN "
                "(SELECT id FROM visual_observations ORDER BY id DESC LIMIT ?)",
                (self._history_limit,),
            )
            conn.commit()
            obj = self._row_to_obj(row)
        with self._lock:
            self._session.append({**entry, "object_name": name})
        return obj

    def record_observation(
        self,
        object_name: str,
        *,
        cx: float | None = None,
        cy: float | None = None,
        confidence: float = 0.5,
        source: str = "vision",
        pan: float | None = None,
        tilt: float | None = None,
    ) -> None:
        entry = {
            "object_name": (object_name or "").strip(),
            "cx": cx,
            "cy": cy,
            "confidence": float(confidence),
            "source": source,
            "pan": pan,
            "tilt": tilt,
            "ts": _now_iso(),
        }
        if not entry["object_name"]:
            return
        with self._lock:
            self._session.append(entry)

    def update_from_scene(
        self,
        objects: Iterable[Any],
        *,
        pan: float | None = None,
        tilt: float | None = None,
        zoom: float | None = None,
        min_confidence: float = 0.55,
        remember_new: bool = True,
    ) -> list[dict[str, Any]]:
        """Actualise la mémoire à partir d'objets de scène structurés."""
        updated: list[dict[str, Any]] = []
        for raw in objects:
            item = raw if isinstance(raw, dict) else (
                raw.to_dict() if hasattr(raw, "to_dict") else {}
            )
            name = str(item.get("name", "")).strip()
            if not name or _norm(name) in _EPHEMERAL:
                continue
            confidence = float(item.get("confidence", 0.5) or 0.0)
            if confidence < min_confidence:
                continue
            with self._lock, closing(self._connect()) as conn:
                exists = self._find_exact(conn, name) is not None
            if exists or remember_new:
                try:
                    obj = self.remember(
                        name,
                        description=str(item.get("description", "")),
                        location=str(item.get("location", "")),
                        cx=item.get("cx"),
                        cy=item.get("cy"),
                        confidence=confidence,
                        source="vision",
                        pan=pan,
                        tilt=tilt,
                        zoom=zoom,
                    )
                    updated.append(obj.to_dict())
                except Exception:
                    continue
        return updated

    def touch_missed(self, name: str) -> VisualObject | None:
        """Signale qu'un objet recherché n'a pas été confirmé visuellement."""
        with self._lock, closing(self._connect()) as conn:
            row = self._find_exact(conn, name)
            if row is None:
                return None
            conn.execute(
                "UPDATE visual_objects SET last_checked=?, missed_count=missed_count+1 WHERE id=?",
                (_now_iso(), row["id"]),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM visual_objects WHERE id=?", (row["id"],)).fetchone()
            return self._row_to_obj(row)

    def verify(
        self,
        name: str,
        *,
        cx: float | None = None,
        cy: float | None = None,
        confidence: float = 0.8,
        pan: float | None = None,
        tilt: float | None = None,
        zoom: float | None = None,
    ) -> VisualObject | None:
        """Confirme une observation actuelle (met à jour position et date)."""
        with self._lock, closing(self._connect()) as conn:
            row = self._find_exact(conn, name)
        if row is None:
            return None
        obj = self.remember(
            row["name"],
            cx=cx,
            cy=cy,
            confidence=confidence,
            source="verification",
            pan=pan,
            tilt=tilt,
            zoom=zoom,
        )
        if obj is None:
            return None
        # Confirmation visuelle datée : efface le doute d'une absence précédente.
        with self._lock, closing(self._connect()) as conn:
            conn.execute(
                "UPDATE visual_objects SET last_checked=?, missed_count=0 WHERE id=?",
                (_now_iso(), obj.id),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM visual_objects WHERE id=?", (obj.id,)).fetchone()
            return self._row_to_obj(row) if row is not None else obj

    def set_user_info(self, name: str, info: str) -> VisualObject | None:
        with self._lock, closing(self._connect()) as conn:
            row = self._find_exact(conn, name)
            if row is None:
                return None
            conn.execute(
                "UPDATE visual_objects SET user_info=? WHERE id=?", (info.strip(), row["id"])
            )
            conn.commit()
            row = conn.execute("SELECT * FROM visual_objects WHERE id=?", (row["id"],)).fetchone()
            return self._row_to_obj(row)

    # --------------------------------------------------------------- lecture
    def list_objects(self, limit: int = 50) -> list[VisualObject]:
        limit = max(1, min(int(limit), 500))
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM visual_objects ORDER BY last_seen DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._row_to_obj(r) for r in rows]

    def search(self, query: str, limit: int = 5) -> list[VisualObject]:
        query_norm = _norm(query)
        objects = self.list_objects(500)
        with self._lock:
            session_objs = [self._entry_to_obj(e) for e in self._session_objects.values()]
        for sobj in session_objs:
            if all(_norm(o.name) != _norm(sobj.name) for o in objects):
                objects.append(sobj)
        if not query_norm:
            return objects[:limit]
        tokens = [t for t in query_norm.split() if len(t) >= 2]
        scored: list[tuple[float, VisualObject]] = []
        for obj in objects:
            name_norm = _norm(obj.name)
            haystack = " ".join(
                _norm(x) for x in (obj.name, obj.description, obj.location, obj.user_info)
            )
            score = 0.0
            if query_norm == name_norm:
                score = 5.0
            elif query_norm in name_norm or name_norm in query_norm:
                score = 3.0 + min(len(name_norm), len(query_norm)) / 100.0
            elif query_norm in haystack:
                score = 2.0
            else:
                name_tokens = set(name_norm.split())
                overlap = len(set(tokens) & name_tokens)
                hay_overlap = len(set(tokens) & set(haystack.split()))
                score = overlap * 1.0 + hay_overlap * 0.25
                if tokens and overlap == 0:
                    # Tolérance faute de frappe simple sur le nom.
                    score += sum(0.4 for t in tokens if any(t in nt or nt in t for nt in name_tokens if len(nt) >= 3))
            if score > 0.5:
                scored.append((score, obj))
        scored.sort(key=lambda pair: (pair[0], pair[1].last_seen), reverse=True)
        return [obj for _, obj in scored[:limit]]

    def get(self, name: str, *, include_session: bool = True) -> VisualObject | None:
        query = (name or "").strip()
        if not query:
            return None
        with self._lock, closing(self._connect()) as conn:
            row = self._find_exact(conn, query)
            if row is not None:
                return self._row_to_obj(row)
            # Retrouve "clavier" dans "Clavier mécanique" sans ambiguïté.
            rows = conn.execute("SELECT * FROM visual_objects ORDER BY last_seen DESC").fetchall()
            qnorm = _norm(query)
            matches = [
                r for r in rows
                if qnorm and (qnorm in r["name_norm"] or r["name_norm"] in qnorm)
            ]
            if len(matches) == 1:
                return self._row_to_obj(matches[0])
        # Objets éphémères de session (RAM uniquement).
        with self._lock:
            if not include_session:
                return None
            exact = self._session_objects.get(_norm(query))
            if exact is not None:
                return self._entry_to_obj(exact)
            qnorm = _norm(query)
            session_hits = [
                entry
                for key, entry in self._session_objects.items()
                if qnorm and (qnorm in key or key in qnorm)
            ]
        if len(session_hits) == 1:
            return self._entry_to_obj(session_hits[0])
        found = self.search(query, limit=1)
        return found[0] if found else None

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        limit = max(1, min(int(limit), self._history_limit))
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM visual_observations ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def recent_session(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._session)[-max(1, limit):]

    # ---------------------------------------------------------- suppression
    def clear(self, *, include_persistent: bool = True) -> dict[str, int]:
        with self._lock:
            n_session = len(self._session)
            self._session.clear()
            self._session_objects.clear()
            if not include_persistent:
                return {"session_cleared": n_session, "persistent_cleared": 0}
            with closing(self._connect()) as conn:
                n_objects = conn.execute("SELECT COUNT(*) FROM visual_objects").fetchone()[0]
                n_obs = conn.execute("SELECT COUNT(*) FROM visual_observations").fetchone()[0]
                conn.execute("DELETE FROM visual_objects")
                conn.execute("DELETE FROM visual_observations")
                conn.commit()
            return {
                "session_cleared": n_session,
                "persistent_cleared": int(n_objects) + int(n_obs),
            }

    def clear_session(self) -> int:
        with self._lock:
            count = len(self._session) + len(self._session_objects)
            self._session.clear()
            self._session_objects.clear()
            return count

    def stats(self) -> dict[str, Any]:
        with self._lock, closing(self._connect()) as conn:
            objects = int(conn.execute("SELECT COUNT(*) FROM visual_objects").fetchone()[0])
            observations = int(conn.execute("SELECT COUNT(*) FROM visual_observations").fetchone()[0])
        with self._lock:
            session_count = len(self._session)
        return {
            "objects": objects,
            "observations": observations,
            "session_observations": session_count,
            "persistent": objects > 0,
        }
