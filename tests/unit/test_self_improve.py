"""Tests unitaires du moteur d'auto-amélioration encadrée (Phase 2)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from stanley.self_improve import SelfImproveEngine, SelfImproveError, validate_rel_path
from stanley.self_improve.policy import contains_secret


def _load_watchdog():
    path = Path(__file__).resolve().parents[2] / "scripts" / "watchdog_rollback.py"
    spec = importlib.util.spec_from_file_location("watchdog_rollback", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )


def _init_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@local")
    _git(repo, "config", "user.name", "Test")
    css = repo / "ui" / "src" / "style.css"
    css.parent.mkdir(parents=True)
    css.write_text(":root {\n  --accent: #79cbdc;\n}\n", encoding="utf-8")
    sec = repo / "src" / "stanley" / "security" / "consent.py"
    sec.parent.mkdir(parents=True)
    sec.write_text("ALLOWED = True\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo


class _FakeReply:
    def __init__(self, text: str) -> None:
        self.text = text


def test_policy_allowlist_denylist_and_secrets():
    # Denylist bloquée dans tous les niveaux
    for blocked in (
        ".env",
        ".env.local",
        "src/stanley/security/consent.py",
        "src/stanley/self_improve/policy.py",
        "src/stanley/config.py",
        "src/stanley/__main__.py",
        "stanley.cmd",
        "../evil.py",
    ):
        assert validate_rel_path(blocked, tier="safe")[0] is False
        assert validate_rel_path(blocked, tier="extended")[0] is False

    # Niveau safe
    assert validate_rel_path("ui/src/style.css", tier="safe")[0] is True
    assert validate_rel_path("src/stanley/scene3d/models.py", tier="safe")[0] is True
    assert validate_rel_path("src/stanley/brain/assistant.py", tier="safe")[0] is False

    # Niveau extended
    assert validate_rel_path("src/stanley/brain/assistant.py", tier="extended")[0] is True
    assert validate_rel_path("src/stanley/services/weather.py", tier="extended")[0] is True

    # Détection de secrets
    assert contains_secret("token = 'gsk_1234567890abcdefghijklmnop'") is True
    assert contains_secret("color: #ffaa00;") is False


def test_engine_propose_apply_rollback_lifecycle(tmp_path: Path):
    repo = _init_repo(tmp_path)
    storage = tmp_path / "storage"
    css_path = repo / "ui" / "src" / "style.css"
    original = css_path.read_text(encoding="utf-8")

    async def fake_llm(messages, **kwargs):
        return _FakeReply(
            json.dumps(
                {
                    "summary": "Passer l'accent en ambre",
                    "edits": [
                        {
                            "path": "ui/src/style.css",
                            "search": "--accent: #79cbdc;",
                            "replace": "--accent: #d3b27e;",
                        }
                    ],
                }
            )
        )

    engine = SelfImproveEngine(
        repo,
        storage,
        llm_chat=fake_llm,
        verify_runner=lambda wt, files: (True, "tests ok"),
        ui_builder=lambda ui_dir: (True, "ui build ok"),
    )

    prop = asyncio.run(engine.propose("Change la couleur d'accent en ambre"))
    assert prop["status"] == "ready"
    assert "+  --accent: #d3b27e;" in prop["diff"]
    # Fichier live intact avant apply()
    assert css_path.read_text(encoding="utf-8") == original
    # Worktree temporaire nettoyé
    assert list((storage / "worktrees").iterdir()) == []

    # Confirmation obligatoire
    with pytest.raises(SelfImproveError, match="confirmation_requise"):
        engine.apply(prop["id"], confirmed=False)

    applied = engine.apply(prop["id"], confirmed=True)
    assert applied["status"] == "applied"
    assert applied["applied_commit"]
    assert "#d3b27e" in css_path.read_text(encoding="utf-8")
    tags = _git(repo, "tag", "--list").stdout.splitlines()
    assert f"selfmod-pre-{prop['id']}" in tags

    rolled = engine.rollback(prop["id"])
    assert rolled["status"] == "rolled_back"
    assert css_path.read_text(encoding="utf-8") == original


def test_engine_blocks_failed_checks_and_denylist(tmp_path: Path):
    repo = _init_repo(tmp_path)
    storage = tmp_path / "storage"
    css_path = repo / "ui" / "src" / "style.css"
    original = css_path.read_text(encoding="utf-8")

    async def fail_llm(messages, **kwargs):
        return _FakeReply(
            json.dumps(
                {
                    "summary": "Edit invalide",
                    "edits": [
                        {
                            "path": "ui/src/style.css",
                            "search": "--accent: #79cbdc;",
                            "replace": "--accent: broken;",
                        }
                    ],
                }
            )
        )

    engine_fail = SelfImproveEngine(
        repo,
        storage,
        llm_chat=fail_llm,
        verify_runner=lambda wt, files: (False, "FAILED"),
    )
    prop = asyncio.run(engine_fail.propose("Casse le CSS"))
    assert prop["status"] == "failed_checks"
    with pytest.raises(SelfImproveError, match="proposition_non_applicable"):
        engine_fail.apply(prop["id"], confirmed=True)
    assert css_path.read_text(encoding="utf-8") == original

    async def deny_llm(messages, **kwargs):
        return _FakeReply(
            json.dumps(
                {
                    "summary": "Touche la sécurité",
                    "edits": [
                        {
                            "path": "src/stanley/security/consent.py",
                            "search": "ALLOWED = True",
                            "replace": "ALLOWED = False",
                        }
                    ],
                }
            )
        )

    engine_deny = SelfImproveEngine(
        repo,
        storage,
        llm_chat=deny_llm,
        verify_runner=lambda wt, files: (True, "ok"),
    )
    with pytest.raises(SelfImproveError, match="chemin_interdit"):
        asyncio.run(engine_deny.propose("Désactive le consentement"))


def test_watchdog_rollback_resets_head(tmp_path: Path):
    repo = _init_repo(tmp_path)
    storage = tmp_path / "storage"
    proposals_dir = storage / "proposals"
    proposals_dir.mkdir(parents=True)

    base_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
    (repo / "ui" / "src" / "style.css").write_text(":root { --accent: #ff0000; }\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "bad selfmod")

    proposal_id = "20261227-120000-abc123"
    (proposals_dir / f"{proposal_id}.json").write_text(
        json.dumps({"id": proposal_id, "status": "applied"}), encoding="utf-8"
    )
    (storage / "pending_boot.json").write_text(
        json.dumps({"proposal_id": proposal_id, "rollback_commit": base_sha}), encoding="utf-8"
    )

    watchdog = _load_watchdog()
    assert watchdog.run_watchdog(repo, storage) is True
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == base_sha
    assert not (storage / "pending_boot.json").exists()
    prop_after = json.loads((proposals_dir / f"{proposal_id}.json").read_text(encoding="utf-8"))
    assert prop_after["status"] == "rolled_back"
    assert prop_after["error"] == "watchdog_boot_crash"
