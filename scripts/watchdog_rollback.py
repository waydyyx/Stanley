"""Watchdog de rollback automatique si Stanley crashe au démarrage après un patch."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

_RE_SHA = re.compile(r"^[0-9a-f]{7,40}$", re.I)
_RE_PROPOSAL_ID = re.compile(r"^[A-Za-z0-9_-]{4,48}$")


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )


def run_watchdog(repo_root: Path, storage_dir: Path) -> bool:
    pending_file = storage_dir / "pending_boot.json"
    if not pending_file.is_file():
        return False

    try:
        pending = json.loads(pending_file.read_text(encoding="utf-8"))
    except Exception:
        return False

    rollback_commit = str(pending.get("rollback_commit", "")).strip()
    applied_commit = str(pending.get("applied_commit", "")).strip()
    proposal_id = str(pending.get("proposal_id", "")).strip()
    if not _RE_SHA.match(rollback_commit):
        return False

    head_res = _git(repo_root, "rev-parse", "HEAD")
    head = head_res.stdout.strip() if head_res.returncode == 0 else ""
    if not head:
        return False

    # Si HEAD a déjà bougé ailleurs qu'au commit appliqué, ne jamais écraser le dépôt.
    if applied_commit and _RE_SHA.match(applied_commit) and not head.lower().startswith(applied_commit.lower()):
        try:
            pending_file.unlink()
        except OSError:
            pass
        return False

    target_sha = applied_commit if (applied_commit and _RE_SHA.match(applied_commit)) else head
    rev = _git(
        repo_root,
        "-c",
        "user.name=Stanley",
        "-c",
        "user.email=stanley@local",
        "revert",
        "--no-edit",
        target_sha,
    )
    if rev.returncode != 0:
        _git(repo_root, "revert", "--abort")
        return False

    if _RE_PROPOSAL_ID.match(proposal_id):
        prop_file = storage_dir / "proposals" / f"{proposal_id}.json"
        if prop_file.is_file():
            try:
                prop = json.loads(prop_file.read_text(encoding="utf-8"))
                if isinstance(prop, dict):
                    prop["status"] = "rolled_back"
                    prop["error"] = "watchdog_boot_crash"
                    prop_file.write_text(json.dumps(prop, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                pass

    try:
        pending_file.unlink()
    except OSError:
        pass
    return True


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    ok = run_watchdog(root, root / "data" / "self_improve")
    sys.exit(0 if ok else 1)
