"""Agenda, rappels, minuteurs et récurrences persistants en SQLite local."""

from __future__ import annotations

import calendar
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


class OrganizerError(RuntimeError):
    pass


RECURRENCES = ("none", "daily", "weekly", "monthly")


def parse_dt(value: str | None) -> datetime:
    raw = (value or "").strip()
    if not raw:
        raise OrganizerError("date_manquante")
    try:
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise OrganizerError("date_invalide") from exc
    if dt.tzinfo is None:
        dt = dt.astimezone()
    return dt


def iso(dt: datetime) -> str:
    return dt.astimezone().isoformat(timespec="seconds")


def next_occurrence(dt: datetime, recurrence: str) -> datetime:
    rec = (recurrence or "none").lower()
    if rec == "daily":
        return dt + timedelta(days=1)
    if rec == "weekly":
        return dt + timedelta(days=7)
    if rec == "monthly":
        y, m = dt.year, dt.month + 1
        if m > 12:
            y, m = y + 1, 1
        day = min(dt.day, calendar.monthrange(y, m)[1])
        return dt.replace(year=y, month=m, day=day)
    return dt


class Organizer:
    """Stocke événements, rappels et minuteurs ; aucune donnée n'est envoyée en ligne."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS events ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, start_iso TEXT NOT NULL, "
                "end_iso TEXT, recurrence TEXT NOT NULL DEFAULT 'none', location TEXT NOT NULL DEFAULT '', "
                "notes TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS reminders ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, due_iso TEXT NOT NULL, "
                "recurrence TEXT NOT NULL DEFAULT 'none', done INTEGER NOT NULL DEFAULT 0, "
                "ack_at TEXT, created_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS timers ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT NOT NULL, due_iso TEXT NOT NULL, "
                "done INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL)"
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    @staticmethod
    def _row(row: sqlite3.Row) -> dict[str, Any]:
        return dict(row)

    # ------------------------------------------------------------- événements
    def add_event(
        self,
        title: str,
        start: str,
        *,
        end: str | None = None,
        recurrence: str = "none",
        location: str = "",
        notes: str = "",
    ) -> dict[str, Any]:
        clean = " ".join((title or "").split()).strip()
        if not clean:
            raise OrganizerError("titre_manquant")
        start_dt = parse_dt(start)
        end_dt = parse_dt(end) if end else start_dt + timedelta(hours=1)
        if end_dt < start_dt:
            raise OrganizerError("fin_avant_debut")
        rec = (recurrence or "none").lower()
        if rec not in RECURRENCES:
            raise OrganizerError("recurrence_invalide")
        now = iso(datetime.now().astimezone())
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO events(title, start_iso, end_iso, recurrence, location, notes, created_at) VALUES (?,?,?,?,?,?,?)",
                (clean[:200], iso(start_dt), iso(end_dt), rec, (location or "")[:200], (notes or "")[:1000], now),
            )
            row = conn.execute("SELECT * FROM events WHERE id=?", (cur.lastrowid,)).fetchone()
        return self._row(row)

    def list_events(self, *, start: str | None = None, end: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        start_dt = parse_dt(start) if start else None
        end_dt = parse_dt(end) if end else None
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM events ORDER BY start_iso ASC").fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            item = self._row(row)
            sdt = parse_dt(item["start_iso"])
            edt = parse_dt(item["end_iso"]) if item.get("end_iso") else sdt + timedelta(hours=1)
            duration = edt - sdt
            if item.get("recurrence", "none") != "none":
                # Développe les occurrences dans la fenêtre demandée (max 60).
                cursor = sdt
                guard = 0
                while guard < 60:
                    cur_end = cursor + duration
                    if start_dt and cur_end < start_dt:
                        cursor = next_occurrence(cursor, item["recurrence"])
                        guard += 1
                        continue
                    if end_dt and cursor > end_dt:
                        break
                    if (not start_dt or cur_end >= start_dt) and (not end_dt or cursor <= end_dt):
                        occ = dict(item)
                        occ["start_iso"] = iso(cursor)
                        occ["end_iso"] = iso(cur_end)
                        out.append(occ)
                    cursor = next_occurrence(cursor, item["recurrence"])
                    guard += 1
            else:
                if start_dt and edt < start_dt:
                    continue
                if end_dt and sdt > end_dt:
                    continue
                out.append(item)
        out.sort(key=lambda e: e["start_iso"])
        return out[: max(1, limit)]

    def delete_event(self, event_id: int) -> bool:
        with self._lock, self._connect() as conn:
            return conn.execute("DELETE FROM events WHERE id=?", (int(event_id),)).rowcount > 0

    # --------------------------------------------------------------- rappels
    def add_reminder(self, text: str, due: str, *, recurrence: str = "none") -> dict[str, Any]:
        clean = " ".join((text or "").split()).strip()
        if not clean:
            raise OrganizerError("rappel_vide")
        rec = (recurrence or "none").lower()
        if rec not in RECURRENCES:
            raise OrganizerError("recurrence_invalide")
        due_dt = parse_dt(due)
        now = iso(datetime.now().astimezone())
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reminders(text, due_iso, recurrence, done, created_at) VALUES (?,?,?,0,?)",
                (clean[:300], iso(due_dt), rec, now),
            )
            row = conn.execute("SELECT * FROM reminders WHERE id=?", (cur.lastrowid,)).fetchone()
        return self._row(row)

    def list_reminders(self, *, include_done: bool = False) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if include_done:
                rows = conn.execute("SELECT * FROM reminders ORDER BY due_iso ASC").fetchall()
            else:
                rows = conn.execute("SELECT * FROM reminders WHERE done=0 ORDER BY due_iso ASC").fetchall()
        return [self._row(r) for r in rows]

    def due_reminders(self, now: str | None = None, *, grace_min: int | None = None) -> list[dict[str, Any]]:
        current = parse_dt(now) if now else datetime.now().astimezone()
        items: list[dict[str, Any]] = []
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM reminders WHERE done=0 ORDER BY due_iso ASC").fetchall()
            for row in rows:
                due = parse_dt(row["due_iso"])
                if due <= current:
                    if grace_min is not None and current - due > timedelta(minutes=max(1, grace_min)):
                        continue
                    items.append(self._row(row))
        return items

    def ack_reminder(self, reminder_id: int) -> dict[str, Any]:
        now_dt = datetime.now().astimezone()
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM reminders WHERE id=?", (int(reminder_id),)).fetchone()
            if not row:
                raise OrganizerError("rappel_introuvable")
            rec = row["recurrence"] or "none"
            if rec != "none":
                nxt = next_occurrence(parse_dt(row["due_iso"]), rec)
                conn.execute("UPDATE reminders SET due_iso=?, ack_at=? WHERE id=?", (iso(nxt), iso(now_dt), int(reminder_id)))
            else:
                conn.execute("UPDATE reminders SET done=1, ack_at=? WHERE id=?", (iso(now_dt), int(reminder_id)))
            updated = conn.execute("SELECT * FROM reminders WHERE id=?", (int(reminder_id),)).fetchone()
        return self._row(updated)

    def delete_reminder(self, reminder_id: int) -> bool:
        with self._lock, self._connect() as conn:
            return conn.execute("DELETE FROM reminders WHERE id=?", (int(reminder_id),)).rowcount > 0

    # -------------------------------------------------------------- minuteurs
    def add_timer(self, seconds: int, label: str = "minuteur") -> dict[str, Any]:
        if seconds <= 0 or seconds > 86400 * 7:
            raise OrganizerError("duree_minuteur_invalide")
        now_dt = datetime.now().astimezone()
        due = now_dt + timedelta(seconds=int(seconds))
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO timers(label, due_iso, done, created_at) VALUES (?,?,0,?)",
                ((label or "minuteur")[:100], iso(due), iso(now_dt)),
            )
            row = conn.execute("SELECT * FROM timers WHERE id=?", (cur.lastrowid,)).fetchone()
        return self._row(row)

    def due_timers(self, now: str | None = None) -> list[dict[str, Any]]:
        current = parse_dt(now) if now else datetime.now().astimezone()
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM timers WHERE done=0 ORDER BY due_iso ASC").fetchall()
        return [self._row(r) for r in rows if parse_dt(r["due_iso"]) <= current]

    def ack_timer(self, timer_id: int) -> bool:
        with self._lock, self._connect() as conn:
            return conn.execute("UPDATE timers SET done=1 WHERE id=?", (int(timer_id),)).rowcount > 0
