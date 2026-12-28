"""Moteur cognitif d'apprentissage continu (mémoire épisodique, decay, routage LLM)."""

from __future__ import annotations

import contextlib
import difflib
import re
import sqlite3
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import DATA_DIR
from ..self_improve.policy import contains_secret

_DOMAIN_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("scene3d", ("3d", "scène", "scene", "cube", "sphère", "sphere", "montagne", "village", "forêt", "foret", "maison", "lumière", "lumiere", "animer", "trellis", "comfy", "blender")),
    ("web", ("site", "web", "html", "css", "landing", "design", "interface", "bouton", "dashboard", "page")),
    ("camera", ("caméra", "camera", "pivote", "tourne", "regarde", "suis-moi", "suivi", "visage", "zoom")),
    ("voice", ("voix", "micro", "whisper", "entends", "prononce", "transcription", "vocabulaire", "alias")),
    ("notes", ("note", "notes", "tâche", "tache", "dossier", "rappel")),
    ("code", ("code", "bug", "erreur", "patch", "test", "pytest", "python", "typescript", "worktree", "skill")),
]

_DOMAIN_TO_SKILL = {
    "scene3d": "scene3d-architect",
    "web": "web-design",
    "voice": "voice-intent",
    "camera": "voice-intent",
    "dialogue": "voice-intent",
}

_DEFAULT_ORDER = ["groq", "gemini", "ollama"]


def infer_domain(text: str) -> str:
    low = (text or "").lower()
    for domain, kws in _DOMAIN_KEYWORDS:
        if any(kw in low for kw in kws):
            return domain
    return "dialogue"


def _keywords(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-zà-ÿ0-9_]{3,}", (text or "").lower())}


class LearningEngine:
    """Mémoire épisodique anti-récidive + capteurs implicites + stats fournisseurs LLM."""

    def __init__(
        self,
        db_path: Path | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.db_path = Path(db_path) if db_path is not None else DATA_DIR / "learning.db"
        self._clock = clock
        self._lock = threading.RLock()
        self._last_action: dict[str, Any] | None = None
        self._last_voice: dict[str, Any] | None = None
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS episodes ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts TEXT NOT NULL, "
                "domain TEXT NOT NULL, "
                "trigger_text TEXT NOT NULL, "
                "failure_kind TEXT NOT NULL, "
                "wrong_behavior TEXT NOT NULL DEFAULT '', "
                "lesson TEXT NOT NULL, "
                "utility_score REAL NOT NULL DEFAULT 1.0, "
                "times_applied INTEGER NOT NULL DEFAULT 0, "
                "promoted INTEGER NOT NULL DEFAULT 0, "
                "pinned INTEGER NOT NULL DEFAULT 0, "
                "active INTEGER NOT NULL DEFAULT 1"
                ")"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS provider_stats ("
                "provider TEXT NOT NULL, "
                "domain TEXT NOT NULL, "
                "successes INTEGER NOT NULL DEFAULT 0, "
                "failures INTEGER NOT NULL DEFAULT 0, "
                "avg_latency_ms REAL NOT NULL DEFAULT 0.0, "
                "PRIMARY KEY (provider, domain)"
                ")"
            )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "ts": row["ts"],
            "domain": row["domain"],
            "trigger_text": row["trigger_text"],
            "failure_kind": row["failure_kind"],
            "wrong_behavior": row["wrong_behavior"],
            "lesson": row["lesson"],
            "utility_score": round(float(row["utility_score"]), 2),
            "times_applied": int(row["times_applied"]),
            "promoted": bool(row["promoted"]),
            "pinned": bool(row["pinned"]),
            "active": bool(row["active"]),
        }

    # ------------------------------------------------------------ épisodes
    def record_episode(
        self,
        trigger_text: str,
        lesson: str,
        *,
        domain: str | None = None,
        failure_kind: str = "correction",
        wrong_behavior: str = "",
        utility_score: float = 1.0,
        pinned: bool = False,
    ) -> dict[str, Any]:
        clean_lesson = " ".join((lesson or "").strip().split())
        clean_trigger = " ".join((trigger_text or "").strip().split())
        if not clean_lesson or contains_secret(clean_lesson) or contains_secret(clean_trigger):
            raise ValueError("episode_invalide")
        eff_domain = (domain or infer_domain(f"{clean_trigger} {clean_lesson}")).strip().lower()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM episodes WHERE domain = ? AND LOWER(lesson) = ?",
                (eff_domain, clean_lesson.lower()),
            ).fetchone()
            if row is not None:
                new_score = float(row["utility_score"]) + 0.75
                new_pinned = max(int(row["pinned"]), int(bool(pinned)))
                conn.execute(
                    "UPDATE episodes SET utility_score = ?, active = 1, pinned = ?, ts = ? WHERE id = ?",
                    (new_score, new_pinned, now, row["id"]),
                )
                updated = conn.execute("SELECT * FROM episodes WHERE id = ?", (row["id"],)).fetchone()
                return self._row_to_dict(updated)

            cur = conn.execute(
                "INSERT INTO episodes(ts, domain, trigger_text, failure_kind, wrong_behavior, lesson, utility_score, pinned, active) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
                (
                    now,
                    eff_domain,
                    clean_trigger[:240],
                    str(failure_kind)[:40],
                    str(wrong_behavior)[:240],
                    clean_lesson[:320],
                    float(utility_score),
                    int(bool(pinned)),
                ),
            )
            inserted = conn.execute("SELECT * FROM episodes WHERE id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_dict(inserted)

    def adjust_utility(self, episode_id: int, delta: float) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM episodes WHERE id = ?", (int(episode_id),)).fetchone()
            if row is None:
                return None
            new_score = float(row["utility_score"]) + float(delta)
            active = int(row["active"])
            if new_score <= -1.0 and not int(row["pinned"]):
                active = 0
            conn.execute(
                "UPDATE episodes SET utility_score = ?, active = ? WHERE id = ?",
                (new_score, active, row["id"]),
            )
            updated = conn.execute("SELECT * FROM episodes WHERE id = ?", (row["id"],)).fetchone()
            return self._row_to_dict(updated)

    def pin_episode(self, episode_id: int, pinned: bool = True) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE episodes SET pinned = ?, active = CASE WHEN ? THEN 1 ELSE active END WHERE id = ?",
                (int(bool(pinned)), int(bool(pinned)), int(episode_id)),
            )
            return cur.rowcount > 0

    def delete_episode(self, episode_id: int) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM episodes WHERE id = ?", (int(episode_id),))
            return cur.rowcount > 0

    def list_episodes(self, limit: int = 40, *, active_only: bool = False) -> list[dict[str, Any]]:
        n = max(1, min(200, int(limit)))
        where = "WHERE active = 1" if active_only else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM episodes {where} ORDER BY pinned DESC, utility_score DESC, id DESC LIMIT ?",
                (n,),
            ).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def recall_lessons(self, query: str, *, domain: str | None = None, limit: int = 2) -> tuple[str, list[int]]:
        q_words = _keywords(query)
        eff_domain = (domain or infer_domain(query)).strip().lower()
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM episodes WHERE active = 1").fetchall()
            scored: list[tuple[float, sqlite3.Row]] = []
            for row in rows:
                ep_words = _keywords(f"{row['trigger_text']} {row['lesson']}")
                overlap = len(q_words & ep_words)
                if overlap == 0:
                    continue
                score = float(overlap) + (2.0 if row["domain"] == eff_domain else 0.0) + 0.4 * float(row["utility_score"])
                if row["pinned"]:
                    score += 1.0
                scored.append((score, row))
            if not scored:
                return "", []
            scored.sort(key=lambda item: (-item[0], -int(item[1]["id"])))
            chosen = [row for _, row in scored[: max(1, limit)]]
            ids = [int(r["id"]) for r in chosen]
            conn.executemany(
                "UPDATE episodes SET times_applied = times_applied + 1 WHERE id = ?",
                [(i,) for i in ids],
            )

        lines = ["LEÇONS APPRISES (ÉVITER LES ERREURS PASSÉES) :"]
        for row in chosen:
            lines.append(f"- {row['lesson']}")
        block = "\n".join(lines)[:450]
        return block, ids

    # --------------------------------------------------- capteurs implicites
    def note_action(
        self,
        user_text: str,
        action: str | None,
        *,
        domain: str | None = None,
        episode_ids: list[int] | None = None,
        provider: str | None = None,
    ) -> None:
        with self._lock:
            self._last_action = {
                "ts": self._clock(),
                "user_text": user_text,
                "action": action,
                "domain": domain or infer_domain(user_text),
                "episode_ids": list(episode_ids or []),
                "provider": provider,
            }

    def observe_undo(self) -> dict[str, Any] | None:
        with self._lock:
            last = self._last_action
            if last is None:
                return None
            if self._clock() - float(last["ts"]) > 20.0:
                self._last_action = None
                return None
            self._last_action = None

        for ep_id in last.get("episode_ids") or []:
            self.adjust_utility(int(ep_id), -0.8)
        if last.get("provider"):
            self.record_provider_outcome(str(last["provider"]), str(last["domain"]), ok=False)
        action_label = last.get("action") or "action"
        user_text = str(last.get("user_text") or "")
        return self.record_episode(
            user_text,
            f"Demande « {user_text[:60]} » annulée rapidement après {action_label} : mieux vérifier l'intention.",
            domain=str(last["domain"]),
            failure_kind="implicit_undo",
            wrong_behavior=str(action_label),
            utility_score=0.8,
        )

    def observe_voice_turn(
        self,
        raw_text: str,
        *,
        succeeded: bool,
        lexicon: Any | None = None,
        auto_alias: bool = True,
    ) -> dict[str, Any] | None:
        clean = (raw_text or "").strip()
        if not clean:
            return None
        now = self._clock()
        episode: dict[str, Any] | None = None
        with self._lock:
            prev = self._last_voice
            self._last_voice = {"ts": now, "text": clean, "succeeded": bool(succeeded)}
        if prev is not None and not prev["succeeded"] and (now - float(prev["ts"])) <= 15.0:
            prev_text = str(prev["text"])
            ratio = difflib.SequenceMatcher(None, prev_text.lower(), clean.lower()).ratio()
            if prev_text.lower() != clean.lower() and 0.45 <= ratio <= 0.93 and len(prev_text.split()) <= 7:
                if auto_alias and lexicon is not None and len(prev_text.split()) <= 4:
                    try:
                        lexicon.set_replacement(prev_text, clean)
                    except Exception:
                        pass
                episode = self.record_episode(
                    prev_text,
                    f"Répétition vocale probable : « {prev_text} » corrigé en « {clean} ».",
                    domain="voice",
                    failure_kind="implicit_voice_repeat",
                    wrong_behavior=prev_text,
                    utility_score=1.0,
                )
        return episode

    # ---------------------------------------------------- stats fournisseurs
    def record_provider_outcome(
        self,
        provider: str | None,
        domain: str,
        *,
        ok: bool,
        latency_ms: float = 0.0,
    ) -> None:
        prov = (provider or "").strip().lower()
        if not prov:
            return
        dom = (domain or "dialogue").strip().lower()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM provider_stats WHERE provider = ? AND domain = ?",
                (prov, dom),
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO provider_stats(provider, domain, successes, failures, avg_latency_ms) VALUES (?, ?, ?, ?, ?)",
                    (prov, dom, 1 if ok else 0, 0 if ok else 1, float(latency_ms)),
                )
            else:
                succ = int(row["successes"]) + (1 if ok else 0)
                fail = int(row["failures"]) + (0 if ok else 1)
                total = succ + fail
                prev_avg = float(row["avg_latency_ms"])
                new_avg = prev_avg if latency_ms <= 0 else ((prev_avg * (total - 1)) + float(latency_ms)) / max(1, total)
                conn.execute(
                    "UPDATE provider_stats SET successes = ?, failures = ?, avg_latency_ms = ? WHERE provider = ? AND domain = ?",
                    (succ, fail, new_avg, prov, dom),
                )

    def has_provider_stats(self, domain: str | None = None) -> bool:
        with self._lock, self._connect() as conn:
            if domain:
                row = conn.execute(
                    "SELECT COUNT(*) AS c FROM provider_stats WHERE domain = ?", (domain.strip().lower(),)
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS c FROM provider_stats").fetchone()
            return bool(row and int(row["c"]) > 0)

    def recommended_provider_order(self, domain: str, base_order: list[str] | None = None) -> list[str]:
        order = list(base_order or _DEFAULT_ORDER)
        dom = (domain or "dialogue").strip().lower()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT provider, successes, failures, avg_latency_ms FROM provider_stats WHERE domain = ?",
                (dom,),
            ).fetchall()
        stats_map = {str(r["provider"]).lower(): r for r in rows}

        def _score(prov: str) -> tuple[float, float, int]:
            row = stats_map.get(prov.lower())
            if row is None:
                return (0.5, 0.0, -order.index(prov))
            succ = int(row["successes"])
            fail = int(row["failures"])
            # Lissage Laplace léger pour éviter qu'un unique essai renverse tout.
            rate = (succ + 1.0) / (succ + fail + 2.0)
            return (rate, -float(row["avg_latency_ms"]), -order.index(prov))

        return sorted(order, key=_score, reverse=True)

    # -------------------------------------------------------- consolidation
    def consolidate(self, skill_store: Any | None = None) -> dict[str, Any]:
        pruned = 0
        promoted = 0
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE episodes SET active = 0 WHERE active = 1 AND pinned = 0 AND utility_score <= -1.0"
            )
            pruned = int(cur.rowcount or 0)
            candidates = conn.execute(
                "SELECT * FROM episodes WHERE active = 1 AND promoted = 0 AND (utility_score >= 1.75 OR pinned = 1)"
            ).fetchall()
            if skill_store is not None:
                for row in candidates:
                    slug = _DOMAIN_TO_SKILL.get(str(row["domain"]).lower())
                    if not slug:
                        continue
                    try:
                        skill_store.append_learned_rule(slug, str(row["lesson"]))
                        conn.execute("UPDATE episodes SET promoted = 1 WHERE id = ?", (row["id"],))
                        promoted += 1
                    except Exception:
                        continue
        return {"ok": True, "promoted": promoted, "pruned": pruned, **self.summary()}

    def summary(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            active = int(conn.execute("SELECT COUNT(*) FROM episodes WHERE active = 1").fetchone()[0])
            promoted = int(conn.execute("SELECT COUNT(*) FROM episodes WHERE promoted = 1").fetchone()[0])
            pruned = int(conn.execute("SELECT COUNT(*) FROM episodes WHERE active = 0").fetchone()[0])
            p_rows = conn.execute(
                "SELECT provider, domain, successes, failures, avg_latency_ms FROM provider_stats ORDER BY domain, provider"
            ).fetchall()
        stats = [
            {
                "provider": r["provider"],
                "domain": r["domain"],
                "successes": int(r["successes"]),
                "failures": int(r["failures"]),
                "rate": round(int(r["successes"]) / max(1, int(r["successes"]) + int(r["failures"])), 2),
                "avg_latency_ms": round(float(r["avg_latency_ms"]), 1),
            }
            for r in p_rows
        ]
        return {
            "active_episodes": active,
            "promoted_count": promoted,
            "pruned_count": pruned,
            "provider_stats": stats,
            "recent_episodes": self.list_episodes(15),
        }
