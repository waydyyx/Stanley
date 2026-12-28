"""Banc d'essai personnel (Golden Cases) pour bloquer les régressions."""

from __future__ import annotations

import json
import secrets
import threading
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import DATA_DIR
from ..self_improve.policy import contains_secret

_MAX_CASES = 200


class GoldenSuite:
    """Stocke les cas réels corrigés et permet de les rejouer automatiquement."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else DATA_DIR / "golden_cases.json"
        self._lock = threading.RLock()
        self._cases: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if not self.path.is_file():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self._cases = [item for item in data if isinstance(item, dict)]
        except Exception:
            self._cases = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._cases, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_cases(self, domain: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            if domain:
                dom = domain.strip().lower()
                return [dict(c) for c in self._cases if str(c.get("domain", "")).lower() == dom]
            return [dict(c) for c in self._cases]

    def add_case(
        self,
        input_text: str,
        *,
        domain: str = "general",
        expected_action: str | None = None,
        expected_tool: str | None = None,
        forbidden_tool: str | None = None,
        must_not_contain: str | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        clean_in = (input_text or "").strip()
        if not clean_in or contains_secret(clean_in):
            raise ValueError("cas_golden_invalide")
        clean_dom = (domain or "general").strip().lower()
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            for existing in self._cases:
                if (
                    str(existing.get("input_text", "")).strip().lower() == clean_in.lower()
                    and str(existing.get("domain", "")).lower() == clean_dom
                ):
                    existing.update(
                        {
                            "expected_action": expected_action,
                            "expected_tool": expected_tool,
                            "forbidden_tool": forbidden_tool,
                            "must_not_contain": must_not_contain,
                            "note": note,
                            "updated_at": now,
                        }
                    )
                    self._save()
                    return dict(existing)
            entry = {
                "id": f"gc-{secrets.token_hex(4)}",
                "input_text": clean_in,
                "domain": clean_dom,
                "expected_action": expected_action,
                "expected_tool": expected_tool,
                "forbidden_tool": forbidden_tool,
                "must_not_contain": must_not_contain,
                "note": note,
                "created_at": now,
            }
            self._cases.insert(0, entry)
            self._cases = self._cases[:_MAX_CASES]
            self._save()
            return dict(entry)

    def delete_case(self, case_id: str) -> bool:
        with self._lock:
            before = len(self._cases)
            self._cases = [c for c in self._cases if c.get("id") != case_id]
            if len(self._cases) != before:
                self._save()
                return True
            return False

    def evaluate_cases(self, evaluator: Callable[[dict[str, Any]], tuple[bool, str]]) -> dict[str, Any]:
        cases = self.list_cases()
        passed = 0
        failures: list[dict[str, Any]] = []
        for case in cases:
            ok, reason = evaluator(case)
            if ok:
                passed += 1
            else:
                failures.append({"id": case.get("id"), "input_text": case.get("input_text"), "reason": reason})
        return {"ok": len(failures) == 0, "total": len(cases), "passed": passed, "failures": failures}
