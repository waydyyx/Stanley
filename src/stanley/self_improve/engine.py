"""Moteur d'auto-amélioration encadrée dans un worktree Git isolé."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import DATA_DIR, ROOT_DIR
from .policy import (
    ALLOW_SAFE_EXACT,
    DENY_EXACT,
    DENY_PREFIXES,
    MAX_DIFF_LINES,
    MAX_FILES_PER_PROPOSAL,
    contains_secret,
    list_allowlisted_files,
    normalize_rel_path,
    prefixes_for_tier,
    validate_rel_path,
)

logger = logging.getLogger("stanley.self_improve")

_RE_PROPOSAL_ID = re.compile(r"^[A-Za-z0-9_-]{4,48}$")
_RE_FENCE_JSON = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S | re.I)

_MAX_CONTEXT_FILES = 4
_MAX_FILE_CHARS = 18_000
_MAX_TOTAL_CONTEXT_CHARS = 45_000

_restart_event = threading.Event()


class SelfImproveError(RuntimeError):
    """Erreur métier ou garde-fou lors d'une auto-modification."""


def request_restart() -> None:
    _restart_event.set()


def is_restart_requested() -> bool:
    return _restart_event.is_set()


def clear_restart_request() -> None:
    _restart_event.clear()


def pending_boot_path(storage_dir: Path) -> Path:
    return storage_dir / "pending_boot.json"


def read_pending_boot(storage_dir: Path) -> dict[str, Any] | None:
    path = pending_boot_path(storage_dir)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def clear_pending_boot(storage_dir: Path) -> None:
    path = pending_boot_path(storage_dir)
    try:
        if path.exists():
            path.unlink()
    except OSError:
        logger.warning("Impossible de supprimer %s", path)


def _extract_json_object(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        raise SelfImproveError("reponse_ia_invalide")
    m = _RE_FENCE_JSON.search(text)
    if m:
        text = m.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise SelfImproveError("reponse_ia_invalide")
        text = text[start : end + 1]
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SelfImproveError("reponse_ia_invalide") from exc
    if not isinstance(obj, dict):
        raise SelfImproveError("reponse_ia_invalide")
    return obj


def _public_proposal(data: dict[str, Any], *, include_diff: bool = True) -> dict[str, Any]:
    out = {k: v for k, v in data.items() if k != "snapshots"}
    if not include_diff:
        out.pop("diff", None)
        out.pop("check_log", None)
    return out


class SelfImproveEngine:
    """Propose, teste en worktree isolé, applique avec confirmation et annule (rollback)."""

    def __init__(
        self,
        repo_root: Path = ROOT_DIR,
        storage_dir: Path | None = None,
        *,
        llm_chat: Callable[..., Awaitable[Any]] | None = None,
        journal: Any | None = None,
        settings_provider: Callable[[], Any] | None = None,
        verify_runner: Callable[[Path, list[str]], tuple[bool, str]] | None = None,
        ui_builder: Callable[[Path], tuple[bool, str]] | None = None,
        skill_store: Any | None = None,
        golden_suite: Any | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.storage_dir = Path(storage_dir) if storage_dir is not None else DATA_DIR / "self_improve"
        self._proposals_dir = self.storage_dir / "proposals"
        self._worktrees_dir = self.storage_dir / "worktrees"
        self._llm_chat = llm_chat
        self._journal = journal
        self._settings_provider = settings_provider
        self._verify_runner = verify_runner
        self._ui_builder = ui_builder
        self._skill_store = skill_store
        self._golden_suite = golden_suite
        self._failures: deque[dict[str, Any]] = deque(maxlen=20)
        self._lock = threading.Lock()
        self._proposals_dir.mkdir(parents=True, exist_ok=True)
        self._worktrees_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------- erreurs RAM
    def record_failure(
        self,
        source: str,
        error: str,
        *,
        user_text: str = "",
        tool: str = "",
        hint_file: str = "",
    ) -> dict[str, Any]:
        clean_err = str(error or "erreur_inconnue").strip()[:300]
        clean_user = str(user_text or "").strip()[:200]
        if contains_secret(clean_err):
            clean_err = "erreur_masquee_secret"
        if contains_secret(clean_user):
            clean_user = ""
        entry = {
            "id": f"err-{int(time.time() * 1000) % 100000000}",
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": str(source or "runtime")[:40],
            "tool": str(tool or "")[:60],
            "error": clean_err,
            "user_text": clean_user,
            "hint_file": normalize_rel_path(hint_file) if hint_file else "",
        }
        with self._lock:
            self._failures.appendleft(entry)
        return dict(entry)

    def recent_failures(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._failures]

    async def propose_fix_last_failure(self, failure_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            if not self._failures:
                raise SelfImproveError("aucune_erreur_recente")
            if failure_id:
                target = next((f for f in self._failures if f.get("id") == failure_id), None)
                if target is None:
                    raise SelfImproveError("erreur_introuvable")
            else:
                target = self._failures[0]
        _, default_tier = self._cfg()
        targets: list[str] | None = None
        hint = str(target.get("hint_file") or "")
        if hint:
            ok, _ = validate_rel_path(hint, tier=default_tier, root=self.repo_root)
            if ok:
                targets = [hint]
        prompt = (
            f"Corrige l'erreur suivante ({target['source']}"
            + (f", outil {target['tool']}" if target.get("tool") else "")
            + f") : {target['error']}."
            + (f" Contexte utilisateur : {target['user_text']}" if target.get("user_text") else "")
        )
        return await self.propose(prompt, target_files=targets, tier=default_tier)

    # --------------------------------------------------------------- config/git
    def _cfg(self) -> tuple[bool, str]:
        if self._settings_provider is None:
            return True, "safe"
        try:
            settings = self._settings_provider()
            si = getattr(settings, "self_improve", None)
            if si is None:
                return True, "safe"
            tier = str(getattr(si, "tier", "safe"))
            if tier not in ("safe", "extended", "full"):
                tier = "safe"
            return bool(getattr(si, "enabled", True)), tier
        except Exception:
            return True, "safe"

    def _git(self, *args: str, cwd: Path | None = None, timeout: int = 30) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(cwd or self.repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )

    def _proposal_path(self, proposal_id: str) -> Path:
        if not _RE_PROPOSAL_ID.match(proposal_id or ""):
            raise SelfImproveError("id_proposition_invalide")
        return self._proposals_dir / f"{proposal_id}.json"

    def _load_proposal(self, proposal_id: str) -> dict[str, Any]:
        path = self._proposal_path(proposal_id)
        if not path.is_file():
            raise SelfImproveError(f"proposition_introuvable:{proposal_id}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise SelfImproveError(f"proposition_illisible:{proposal_id}") from exc
        if not isinstance(data, dict):
            raise SelfImproveError(f"proposition_illisible:{proposal_id}")
        return data

    def _save_proposal(self, data: dict[str, Any]) -> None:
        path = self._proposal_path(str(data["id"]))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _log_journal(self, action: str, *, outcome: str, metadata: dict[str, Any]) -> None:
        if self._journal is None:
            return
        try:
            self._journal.log(action, outcome=outcome, metadata=metadata)
        except Exception:
            pass

    # ------------------------------------------------------------------ lecture
    def status(self) -> dict[str, Any]:
        enabled, tier = self._cfg()
        head = self._git("rev-parse", "--short", "HEAD")
        head_commit = head.stdout.strip() if head.returncode == 0 else ""
        st = self._git("status", "--porcelain")
        clean_git = st.returncode == 0 and not st.stdout.strip()

        proposals: list[dict[str, Any]] = []
        if self._proposals_dir.is_dir():
            for path in sorted(self._proposals_dir.glob("*.json"), reverse=True)[:30]:
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        proposals.append(_public_proposal(data, include_diff=False))
                except Exception:
                    continue

        prefixes = prefixes_for_tier(tier)
        return {
            "enabled": enabled,
            "tier": tier,
            "head_commit": head_commit,
            "clean_git": clean_git,
            "allowlist": {"exact": sorted(ALLOW_SAFE_EXACT), "prefixes": list(prefixes)},
            "denylist": {"exact": sorted(DENY_EXACT), "prefixes": list(DENY_PREFIXES)},
            "pending_boot": read_pending_boot(self.storage_dir),
            "recent_failures": self.recent_failures(),
            "proposals": proposals,
        }

    def get_proposal(self, proposal_id: str) -> dict[str, Any]:
        return _public_proposal(self._load_proposal(proposal_id), include_diff=True)

    # ----------------------------------------------------------------- contexte
    def _pick_context_files(self, prompt: str, tier: str, target_files: list[str] | None) -> list[str]:
        if target_files:
            chosen: list[str] = []
            for raw in target_files:
                norm = normalize_rel_path(str(raw))
                ok, reason = validate_rel_path(norm, tier=tier, root=self.repo_root)
                if not ok:
                    raise SelfImproveError(reason)
                if norm not in chosen:
                    chosen.append(norm)
            if len(chosen) > MAX_FILES_PER_PROPOSAL:
                raise SelfImproveError("nombre_fichiers_invalide")
            return chosen

        candidates = list_allowlisted_files(self.repo_root, tier=tier)
        if not candidates:
            return []

        low_prompt = prompt.lower()
        words = {w for w in re.findall(r"[a-zà-ÿ0-9_]{3,}", low_prompt)}

        boosts: dict[str, int] = {}
        if any(k in low_prompt for k in ("ui", "css", "bouton", "couleur", "thème", "theme", "interface", "style", "page")):
            for p, score in (("ui/src/style.css", 6), ("ui/index.html", 5), ("ui/src/main.ts", 4)):
                boosts[p] = boosts.get(p, 0) + score
        if any(k in low_prompt for k in ("3d", "scène", "scene", "lumière", "lumiere", "modèle", "modele", "objet")):
            for p, score in (("src/stanley/scene3d/models.py", 6), ("ui/src/scene3d.ts", 5)):
                boosts[p] = boosts.get(p, 0) + score
        if any(k in low_prompt for k in ("voix", "assistant", "phrase", "commande", "dialogue")):
            boosts["src/stanley/brain/assistant.py"] = boosts.get("src/stanley/brain/assistant.py", 0) + 6
        if any(k in low_prompt for k in ("audio", "micro", "whisper", "stt", "lexique", "tts", "wake")):
            for p, score in (("src/stanley/audio/stt.py", 6), ("src/stanley/audio/voice_service.py", 5), ("src/stanley/audio/lexicon.py", 5)):
                boosts[p] = boosts.get(p, 0) + score
        if any(k in low_prompt for k in ("caméra", "camera", "geste", "visage", "ptz", "vision", "suivi")):
            for p, score in (("src/stanley/vision/gestures.py", 6), ("src/stanley/vision/gaze.py", 5), ("src/stanley/vision/camera_ptz.py", 5)):
                boosts[p] = boosts.get(p, 0) + score
        if any(k in low_prompt for k in ("outil", "agent", "tool", "loop")):
            for p, score in (("src/stanley/agent/tools.py", 6), ("src/stanley/agent/loop.py", 5)):
                boosts[p] = boosts.get(p, 0) + score

        scored: list[tuple[int, str]] = []
        for rel in candidates:
            rel_low = rel.lower()
            stem_low = Path(rel).stem.lower()
            score = boosts.get(rel, 0)
            for word in words:
                if word in stem_low:
                    score += 3
                elif word in rel_low:
                    score += 1
            if score > 0:
                scored.append((score, rel))

        scored.sort(key=lambda item: (-item[0], item[1]))
        picked = [rel for _, rel in scored[:_MAX_CONTEXT_FILES]]
        if not picked:
            for fallback in ("ui/src/style.css", "ui/index.html", "ui/src/main.ts"):
                if fallback in candidates:
                    picked.append(fallback)
        return picked[:_MAX_CONTEXT_FILES]

    def _format_context(self, files: list[str]) -> str:
        chunks: list[str] = []
        total = 0
        for rel in files:
            path = self.repo_root / rel
            if not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if len(text) > _MAX_FILE_CHARS:
                text = text[:_MAX_FILE_CHARS] + "\n[... tronqué ...]"
            remaining = _MAX_TOTAL_CONTEXT_CHARS - total
            if remaining <= 0:
                break
            if len(text) > remaining:
                text = text[:remaining] + "\n[... tronqué ...]"
            total += len(text)
            chunks.append(f"=== FICHIER: {rel} ===\n{text}")
        return "\n\n".join(chunks)

    # --------------------------------------------------------------- proposition
    async def propose(
        self,
        prompt: str,
        *,
        target_files: list[str] | None = None,
        tier: str | None = None,
    ) -> dict[str, Any]:
        cleaned = (prompt or "").strip()
        if len(cleaned) < 4:
            raise SelfImproveError("demande_trop_courte")

        enabled, default_tier = self._cfg()
        if not enabled:
            raise SelfImproveError("auto_amelioration_desactivee")
        eff_tier = tier if tier in ("safe", "extended", "full") else default_tier

        if self._llm_chat is None:
            raise SelfImproveError("llm_indisponible")

        context_files = self._pick_context_files(cleaned, eff_tier, target_files)
        context_blob = self._format_context(context_files)
        prefixes = prefixes_for_tier(eff_tier)
        skill_block = ""
        if self._skill_store is not None:
            try:
                skill_block = self._skill_store.match_prompt_block(cleaned)
            except Exception:
                skill_block = ""

        sys_prompt = (
            "Tu es le moteur d'auto-amélioration de Stanley. "
            "Réponds UNIQUEMENT par un objet JSON valide, sans texte autour.\n"
            "Format strict :\n"
            "{\n"
            '  "summary": "Résumé court de la modification en français",\n'
            '  "edits": [\n'
            "    {\n"
            '      "path": "chemin/relatif.ext",\n'
            '      "search": "extrait exact existant à remplacer (vide uniquement pour créer un nouveau fichier)",\n'
            '      "replace": "nouveau code de remplacement"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            f"Chemins autorisés (niveau {eff_tier}) : exact={sorted(ALLOW_SAFE_EXACT)}, préfixes={list(prefixes)}. "
            "Interdit : .env, security/, self_improve/, config.py, __main__.py, stanley.cmd, secrets. "
            f"Maximum {MAX_FILES_PER_PROPOSAL} fichiers. Garde la modification minimale et propre."
        )
        if skill_block:
            sys_prompt += f"\n\n{skill_block}"
        user_prompt = f"Demande utilisateur : {cleaned}\n\nContexte :\n{context_blob}"
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            reply = await self._llm_chat(messages, temperature=0.1, max_tokens=3200)
        except Exception as exc:
            raise SelfImproveError(f"echec_llm:{exc}") from exc

        raw_text = reply.text if hasattr(reply, "text") else str(reply)
        parsed = _extract_json_object(raw_text)
        summary = str(parsed.get("summary") or cleaned[:80]).strip()
        edits_raw = parsed.get("edits")
        if not isinstance(edits_raw, list) or not (1 <= len(edits_raw) <= MAX_FILES_PER_PROPOSAL):
            raise SelfImproveError("nombre_fichiers_invalide")

        edits: list[dict[str, str]] = []
        for item in edits_raw:
            if not isinstance(item, dict):
                raise SelfImproveError("reponse_ia_invalide")
            norm_path = normalize_rel_path(str(item.get("path", "")))
            ok, reason = validate_rel_path(norm_path, tier=eff_tier, root=self.repo_root)
            if not ok:
                raise SelfImproveError(reason)
            search = str(item.get("search", ""))
            replace = str(item.get("replace", ""))
            if contains_secret(replace):
                raise SelfImproveError("secret_detecte")
            edits.append({"path": norm_path, "search": search, "replace": replace})

        return await asyncio.to_thread(
            self._build_and_verify_proposal, cleaned, eff_tier, summary, edits
        )

    def _cleanup_worktree(self, wt_dir: Path) -> None:
        wt_nm = wt_dir / "ui" / "node_modules"
        try:
            if wt_nm.exists():
                os.rmdir(wt_nm)
        except OSError:
            pass
        try:
            self._git("worktree", "remove", "--force", str(wt_dir))
        except Exception:
            pass
        if wt_dir.exists():
            shutil.rmtree(wt_dir, ignore_errors=True)
        try:
            self._git("worktree", "prune")
        except Exception:
            pass

    def _run_ui_build(self, ui_dir: Path) -> tuple[bool, str]:
        if self._ui_builder is not None:
            return self._ui_builder(ui_dir)
        try:
            res = subprocess.run(
                ["npm.cmd", "run", "build"],
                cwd=str(ui_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            out = (res.stdout or "") + "\n" + (res.stderr or "")
            return res.returncode == 0, out.strip()
        except Exception as exc:
            return False, f"Erreur build UI : {exc}"

    def _default_verify(self, wt_dir: Path, touched_files: list[str]) -> tuple[bool, str]:
        logs: list[str] = []
        all_ok = True

        py_files = [f for f in touched_files if f.endswith(".py")]
        if py_files:
            compile_res = subprocess.run(
                [sys.executable, "-m", "py_compile", *py_files],
                cwd=str(wt_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
            logs.append(f"[py_compile] code={compile_res.returncode}")
            if compile_res.stdout or compile_res.stderr:
                logs.append(((compile_res.stdout or "") + "\n" + (compile_res.stderr or "")).strip())
            if compile_res.returncode != 0:
                all_ok = False

            test_targets = [f for f in touched_files if f.startswith("tests/") and f.endswith(".py")]
            default_tests = ["tests/unit/test_assistant_menu.py", "tests/unit/test_phase1_jarvis.py"]
            if any("src/stanley/audio/" in f for f in touched_files):
                default_tests.extend(["tests/unit/test_audio.py", "tests/unit/test_voice_lexicon.py"])
            if any("src/stanley/vision/" in f for f in touched_files):
                default_tests.extend(["tests/unit/test_follow.py", "tests/unit/test_vision_simule.py"])
            if any("src/stanley/agent/" in f for f in touched_files):
                default_tests.append("tests/unit/test_agent_core.py")
            if any("src/stanley/skills/" in f for f in touched_files):
                default_tests.append("tests/unit/test_skills.py")
            if any("src/stanley/learning/" in f for f in touched_files):
                default_tests.append("tests/unit/test_learning.py")
            if any("src/stanley/web_studio/" in f for f in touched_files):
                default_tests.append("tests/unit/test_web_studio.py")
            for default_test in default_tests:
                if (wt_dir / default_test).is_file() and default_test not in test_targets:
                    test_targets.append(default_test)
            if all_ok and test_targets:
                env = dict(os.environ)
                env["PYTHONPATH"] = str(wt_dir / "src")
                test_res = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", *test_targets],
                    cwd=str(wt_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=90,
                )
                logs.append(f"[pytest] code={test_res.returncode}")
                if test_res.stdout or test_res.stderr:
                    logs.append(((test_res.stdout or "") + "\n" + (test_res.stderr or "")).strip())
                if test_res.returncode != 0:
                    all_ok = False

        ui_touched = any(f.startswith("ui/") for f in touched_files)
        root_nm = self.repo_root / "ui" / "node_modules"
        if ui_touched and root_nm.exists():
            wt_nm = wt_dir / "ui" / "node_modules"
            junction_created = False
            try:
                if not wt_nm.exists():
                    mk = subprocess.run(
                        ["cmd", "/c", "mklink", "/J", str(wt_nm), str(root_nm)],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=15,
                    )
                    if mk.returncode != 0:
                        logs.append(f"[ui junction] échec: {mk.stderr.strip()}")
                        return False, "\n".join(logs)[-8000:]
                    junction_created = True
                ui_ok, ui_log = self._run_ui_build(wt_dir / "ui")
                logs.append(f"[ui build] ok={ui_ok}")
                if ui_log:
                    logs.append(ui_log)
                if not ui_ok:
                    all_ok = False
            finally:
                if junction_created and wt_nm.exists():
                    try:
                        os.rmdir(wt_nm)
                    except OSError:
                        pass

        return all_ok, "\n".join(logs)[-8000:]

    def _build_and_verify_proposal(
        self,
        prompt: str,
        tier: str,
        summary: str,
        edits: list[dict[str, str]],
    ) -> dict[str, Any]:
        proposal_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
        head_res = self._git("rev-parse", "HEAD")
        if head_res.returncode != 0 or not head_res.stdout.strip():
            raise SelfImproveError("depot_git_invalide")
        base_commit = head_res.stdout.strip()

        self._worktrees_dir.mkdir(parents=True, exist_ok=True)
        wt_dir = self._worktrees_dir / proposal_id
        add_res = self._git("worktree", "add", "--detach", str(wt_dir), "HEAD")
        if add_res.returncode != 0:
            raise SelfImproveError("echec_creation_worktree")

        touched_files: list[str] = []
        snapshots: dict[str, str] = {}
        diff = ""
        checks_ok = False
        check_log = ""
        try:
            for edit in edits:
                norm_path = normalize_rel_path(edit["path"])
                ok, reason = validate_rel_path(norm_path, tier=tier, root=wt_dir)
                if not ok:
                    raise SelfImproveError(reason)
                target = wt_dir / norm_path
                search = edit["search"]
                replace = edit["replace"]
                if search == "":
                    if target.exists():
                        raise SelfImproveError(f"fichier_existe_deja:{norm_path}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(replace, encoding="utf-8")
                else:
                    if not target.is_file():
                        raise SelfImproveError(f"fichier_introuvable:{norm_path}")
                    content = target.read_text(encoding="utf-8")
                    occurrences = content.count(search)
                    if occurrences == 0:
                        raise SelfImproveError(f"bloc_introuvable:{norm_path}")
                    if occurrences > 1:
                        raise SelfImproveError(f"bloc_ambigu:{norm_path}")
                    target.write_text(content.replace(search, replace, 1), encoding="utf-8")
                if norm_path not in touched_files:
                    touched_files.append(norm_path)

            for rel in touched_files:
                snapshots[rel] = (wt_dir / rel).read_text(encoding="utf-8")

            self._git("add", "-N", "--", *touched_files, cwd=wt_dir)
            diff = self._git("diff", "--no-color", "--", *touched_files, cwd=wt_dir).stdout
            if not diff.strip():
                raise SelfImproveError("aucun_changement")

            changed_lines = sum(
                1
                for ln in diff.splitlines()
                if (ln.startswith("+") and not ln.startswith("+++"))
                or (ln.startswith("-") and not ln.startswith("---"))
            )
            if changed_lines > MAX_DIFF_LINES:
                raise SelfImproveError(f"patch_trop_grand:{changed_lines}")

            runner = self._verify_runner or self._default_verify
            checks_ok, check_log = runner(wt_dir, touched_files)
        finally:
            self._cleanup_worktree(wt_dir)

        proposal: dict[str, Any] = {
            "id": proposal_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "prompt": prompt,
            "tier": tier,
            "summary": summary,
            "status": "ready" if checks_ok else "failed_checks",
            "files": touched_files,
            "base_commit": base_commit,
            "applied_commit": None,
            "revert_commit": None,
            "backup_tag": None,
            "needs_restart": any(f.endswith(".py") for f in touched_files),
            "diff": diff,
            "check_log": check_log,
            "snapshots": snapshots,
            "error": None if checks_ok else "checks_failed",
        }
        self._save_proposal(proposal)
        self._log_journal(
            "self_improve_propose",
            outcome="ok" if checks_ok else "failed",
            metadata={"id": proposal_id, "ok": checks_ok, "count": len(touched_files)},
        )
        return _public_proposal(proposal, include_diff=True)

    # ------------------------------------------------------- appliquer / retour
    def apply(self, proposal_id: str, *, confirmed: bool = False) -> dict[str, Any]:
        if confirmed is not True:
            raise SelfImproveError("confirmation_requise")
        with self._lock:
            proposal = self._load_proposal(proposal_id)
            status = proposal.get("status")
            if status != "ready":
                raise SelfImproveError(f"proposition_non_applicable:{status}")
            files = list(proposal.get("files") or [])
            tier = str(proposal.get("tier") or "safe")
            for rel in files:
                ok, reason = validate_rel_path(rel, tier=tier, root=self.repo_root)
                if not ok:
                    raise SelfImproveError(reason)

            head = self._git("rev-parse", "HEAD").stdout.strip()
            if head != proposal.get("base_commit"):
                raise SelfImproveError("base_git_modifiee")

            dirty = self._git("status", "--porcelain", "--", *files).stdout.strip()
            if dirty:
                raise SelfImproveError("fichiers_modifies_localement")

            backup_tag = f"selfmod-pre-{proposal_id}"
            self._git("tag", "-f", backup_tag, "HEAD")

            snapshots: dict[str, str] = dict(proposal.get("snapshots") or {})
            created_files: list[str] = []
            for rel in files:
                target = self.repo_root / rel
                if not target.exists():
                    created_files.append(rel)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(snapshots[rel], encoding="utf-8")

            if any(f.startswith("ui/") for f in files):
                ui_ok, ui_log = self._run_ui_build(self.repo_root / "ui")
                if not ui_ok:
                    tracked = [f for f in files if f not in created_files]
                    if tracked:
                        self._git("checkout", "--", *tracked)
                    for rel in created_files:
                        try:
                            (self.repo_root / rel).unlink()
                        except OSError:
                            pass
                    logger.warning("Échec build UI après application %s : %s", proposal_id, ui_log)
                    raise SelfImproveError("echec_build_ui")

            self._git("add", "--", *files)
            msg_summary = str(proposal.get("summary") or "amélioration")[:60]
            commit_res = self._git(
                "-c",
                "user.name=Stanley",
                "-c",
                "user.email=stanley@local",
                "commit",
                "--only",
                "-m",
                f"feat(self-improve): {msg_summary} [{proposal_id}]",
                "--",
                *files,
            )
            if commit_res.returncode != 0:
                self._git("reset", "HEAD", "--", *files)
                tracked = [f for f in files if f not in created_files]
                if tracked:
                    self._git("checkout", "--", *tracked)
                for rel in created_files:
                    try:
                        (self.repo_root / rel).unlink()
                    except OSError:
                        pass
                raise SelfImproveError(f"echec_commit_git:{commit_res.stderr.strip()[:160]}")

            applied_commit = self._git("rev-parse", "HEAD").stdout.strip()
            needs_restart = any(f.endswith(".py") for f in files)
            if needs_restart:
                boot_data = {
                    "proposal_id": proposal_id,
                    "applied_commit": applied_commit,
                    "rollback_commit": proposal["base_commit"],
                    "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
                pending_boot_path(self.storage_dir).write_text(
                    json.dumps(boot_data, ensure_ascii=False, indent=2), encoding="utf-8"
                )

            proposal["status"] = "applied"
            proposal["applied_commit"] = applied_commit
            proposal["backup_tag"] = backup_tag
            proposal["needs_restart"] = needs_restart
            proposal["applied_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._save_proposal(proposal)
            self._log_journal(
                "self_improve_apply",
                outcome="ok",
                metadata={"id": proposal_id, "ok": True, "count": len(files)},
            )
            return _public_proposal(proposal, include_diff=True)

    def rollback(self, proposal_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            target_prop: dict[str, Any] | None = None
            if proposal_id:
                target_prop = self._load_proposal(proposal_id)
            elif self._proposals_dir.is_dir():
                for path in sorted(self._proposals_dir.glob("*.json"), reverse=True):
                    try:
                        data = json.loads(path.read_text(encoding="utf-8"))
                        if isinstance(data, dict) and data.get("status") == "applied":
                            target_prop = data
                            break
                    except Exception:
                        continue
            if target_prop is None:
                raise SelfImproveError("aucun_patch_a_annuler")
            if target_prop.get("status") != "applied":
                raise SelfImproveError(f"patch_non_annulable:{target_prop.get('status')}")

            files = list(target_prop.get("files") or [])
            dirty = self._git("status", "--porcelain", "--", *files).stdout.strip()
            if dirty:
                raise SelfImproveError("fichiers_modifies_localement")

            rev_res = self._git(
                "-c",
                "user.name=Stanley",
                "-c",
                "user.email=stanley@local",
                "revert",
                "--no-edit",
                str(target_prop["applied_commit"]),
            )
            if rev_res.returncode != 0:
                self._git("revert", "--abort")
                raise SelfImproveError("conflit_rollback_git")

            revert_commit = self._git("rev-parse", "HEAD").stdout.strip()
            if any(f.startswith("ui/") for f in files):
                self._run_ui_build(self.repo_root / "ui")

            pending = read_pending_boot(self.storage_dir)
            if pending and pending.get("proposal_id") == target_prop.get("id"):
                clear_pending_boot(self.storage_dir)

            target_prop["status"] = "rolled_back"
            target_prop["revert_commit"] = revert_commit
            target_prop["rolled_back_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            target_prop["needs_restart"] = any(f.endswith(".py") for f in files)
            self._save_proposal(target_prop)
            self._log_journal(
                "self_improve_rollback",
                outcome="ok",
                metadata={"id": str(target_prop["id"]), "ok": True, "count": len(files)},
            )
            return _public_proposal(target_prop, include_diff=True)

    def discard(self, proposal_id: str) -> dict[str, Any]:
        with self._lock:
            proposal = self._load_proposal(proposal_id)
            status = proposal.get("status")
            if status not in ("ready", "failed_checks"):
                raise SelfImproveError(f"proposition_non_ecartable:{status}")
            proposal["status"] = "discarded"
            self._save_proposal(proposal)
            return _public_proposal(proposal, include_diff=True)
