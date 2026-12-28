"""Règles de sécurité (allowlist/denylist, chemins, secrets) pour l'auto-amélioration."""

from __future__ import annotations

import re
from pathlib import Path

DENY_EXACT = {
    ".env",
    "stanley.cmd",
    "pyproject.toml",
    "uv.lock",
    "ui/package.json",
    "ui/package-lock.json",
    "src/stanley/config.py",
    "src/stanley/__main__.py",
}

DENY_PREFIXES = (
    ".env.",
    ".git/",
    ".venv/",
    "data/",
    "models/",
    "scripts/",
    "ui/node_modules/",
    "ui/dist/",
    "src/stanley/security/",
    "src/stanley/self_improve/",
)

ALLOW_SAFE_EXACT = {"ui/index.html"}
ALLOW_SAFE_PREFIXES = ("ui/src/", "src/stanley/scene3d/", "tests/unit/")
ALLOW_EXTENDED_PREFIXES = ALLOW_SAFE_PREFIXES + ("src/stanley/brain/", "src/stanley/services/")
ALLOW_FULL_PREFIXES = ALLOW_EXTENDED_PREFIXES + (
    "src/stanley/audio/",
    "src/stanley/vision/",
    "src/stanley/agent/",
    "src/stanley/memory/",
    "src/stanley/pc/",
    "src/stanley/screen/",
    "src/stanley/bridges/",
    "src/stanley/skills/",
    "src/stanley/learning/",
    "src/stanley/web_studio/",
)
ALLOWED_EXTENSIONS = {".py", ".ts", ".css", ".html", ".json", ".md"}


def prefixes_for_tier(tier: str) -> tuple[str, ...]:
    if tier == "full":
        return ALLOW_FULL_PREFIXES
    if tier == "extended":
        return ALLOW_EXTENDED_PREFIXES
    return ALLOW_SAFE_PREFIXES

MAX_FILES_PER_PROPOSAL = 6
MAX_DIFF_LINES = 600

SECRET_PATTERNS = re.compile(
    r"(gsk_[A-Za-z0-9]{20,}|AIzaSy[A-Za-z0-9_-]{25,}|"
    r"(?:GROQ|GEMINI|PICOVOICE)_(?:API|ACCESS)_KEY\s*=\s*['\"]?[A-Za-z0-9_-]{12,})"
)


def normalize_rel_path(raw: str) -> str:
    norm = (raw or "").strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    while "//" in norm:
        norm = norm.replace("//", "/")
    return norm


def validate_rel_path(raw: str, *, tier: str = "safe", root: Path | None = None) -> tuple[bool, str]:
    norm = normalize_rel_path(raw)
    if not norm or "\x00" in norm or norm.startswith("/") or ":" in norm or ".." in norm.split("/"):
        return False, "chemin_invalide"

    low = norm.lower()
    if low in DENY_EXACT or any(low.startswith(prefix) for prefix in DENY_PREFIXES):
        return False, f"chemin_interdit:{norm}"

    if root is not None:
        root_res = root.resolve()
        cursor = root_res
        for part in Path(norm).parts:
            cursor = cursor / part
            if cursor.exists() and cursor.is_symlink():
                return False, "symlink_interdit"
        try:
            target_res = (root_res / norm).resolve()
        except OSError:
            return False, "chemin_invalide"
        if not target_res.is_relative_to(root_res):
            return False, "chemin_invalide"

    if Path(norm).suffix.lower() not in ALLOWED_EXTENSIONS:
        return False, f"extension_interdite:{norm}"

    prefixes = prefixes_for_tier(tier)
    if low in ALLOW_SAFE_EXACT or any(low.startswith(prefix) for prefix in prefixes):
        return True, "ok"
    return False, f"hors_allowlist:{norm}"


def list_allowlisted_files(root: Path, *, tier: str = "safe") -> list[str]:
    prefixes = prefixes_for_tier(tier)
    found: set[str] = set()

    for rel in ALLOW_SAFE_EXACT:
        candidate = root / rel
        if candidate.is_file():
            ok, _ = validate_rel_path(rel, tier=tier, root=root)
            if ok:
                found.add(rel)

    for prefix in prefixes:
        base = root / prefix
        if not base.is_dir():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            ok, _ = validate_rel_path(rel, tier=tier, root=root)
            if ok:
                found.add(rel)

    return sorted(found)


def contains_secret(text: str) -> bool:
    return bool(SECRET_PATTERNS.search(text or ""))
