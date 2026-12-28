"""Studio Design Web sandboxé avec versioning, audit qualité et export ZIP."""

from __future__ import annotations

import io
import json
import re
import shutil
import threading
import unicodedata
import zipfile
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..config import DATA_DIR
from ..self_improve.policy import contains_secret

_MAX_FILE_BYTES = 250_000
_MAX_VERSIONS = 15
_ALLOWED_ROOT_FILES = {"index.html", "styles.css", "script.js", "README.md"}
_RE_SVG_ASSET = re.compile(r"^assets/[a-z0-9_-]{1,48}\.svg$", re.I)
_RE_FENCE_JSON = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.S | re.I)


class WebStudioError(RuntimeError):
    """Erreur de validation ou d'exécution dans le Studio Web."""


def _slugify(value: str) -> str:
    raw = unicodedata.normalize("NFKD", (value or "").strip().lower())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    if len(raw) < 2:
        raw = "site-web"
    return raw[:48]


def _validate_asset_path(rel: str) -> str:
    norm = (rel or "").strip().replace("\\", "/").lstrip("/")
    if not norm or ".." in norm.split("/") or "\x00" in norm or ":" in norm:
        raise WebStudioError(f"chemin_web_invalide:{rel}")
    if norm in _ALLOWED_ROOT_FILES or _RE_SVG_ASSET.match(norm):
        return norm
    raise WebStudioError(f"fichier_web_interdit:{norm}")


def audit_html(html: str, css: str = "") -> dict[str, Any]:
    """Audit qualité/accessibilité/responsive basique d'une page web générée."""
    low_html = (html or "").lower()
    low_css = (css or "").lower()
    imgs = re.findall(r"<img\b[^>]*>", html or "", re.I)
    checks = {
        "lang": bool(re.search(r"<html\b[^>]*\blang=", low_html)),
        "title": "<title>" in low_html and "</title>" in low_html,
        "viewport": "name=\"viewport\"" in low_html or "name='viewport'" in low_html,
        "semantic": any(tag in low_html for tag in ("<main", "<header", "<nav", "<section", "<footer")),
        "img_alt": all("alt=" in tag.lower() for tag in imgs),
        "responsive_css": any(tok in (low_css + low_html) for tok in ("@media", "display:grid", "display: grid", "display:flex", "display: flex", "clamp(")),
    }
    warnings_map = {
        "lang": "Attribut lang manquant sur <html>.",
        "title": "Balise <title> manquante.",
        "viewport": "Meta viewport responsive manquante.",
        "semantic": "Balises sémantiques HTML5 (header/nav/main/section/footer) absentes.",
        "img_alt": "Une image <img> n'a pas d'attribut alt.",
        "responsive_css": "Aucune règle responsive détectée (@media, grid, flex, clamp).",
    }
    passed = sum(1 for ok in checks.values() if ok)
    score = round(passed * 100 / max(1, len(checks)))
    warnings = [warnings_map[k] for k, ok in checks.items() if not ok]
    return {"score": score, "checks": checks, "warnings": warnings}


def _extract_web_payload(raw: str, fallback_name: str) -> tuple[str, str, dict[str, str]]:
    text = (raw or "").strip()
    if not text:
        raise WebStudioError("reponse_ia_invalide")
    if text.lower().startswith("<!doctype html") or text.lower().startswith("<html"):
        return fallback_name, "Page HTML générée", {"index.html": text}
    m = _RE_FENCE_JSON.search(text)
    candidate = m.group(1) if m else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end <= start:
        raise WebStudioError("reponse_ia_invalide")
    try:
        parsed = json.loads(candidate[start : end + 1])
    except json.JSONDecodeError as exc:
        raise WebStudioError("reponse_ia_invalide") from exc
    files = parsed.get("files") if isinstance(parsed, dict) else None
    if not isinstance(files, dict) or not files:
        raise WebStudioError("fichiers_web_manquants")
    return (
        str(parsed.get("name") or fallback_name).strip(),
        str(parsed.get("summary") or "Mise à jour design").strip(),
        {str(k): str(v) for k, v in files.items()},
    )


class WebStudio:
    """Gestion des sites/pages web créés par Stanley dans data/web_projects."""

    def __init__(
        self,
        projects_dir: Path | None = None,
        *,
        llm_chat: Callable[..., Awaitable[Any]] | None = None,
        skill_store: Any | None = None,
    ) -> None:
        self.projects_dir = Path(projects_dir) if projects_dir is not None else DATA_DIR / "web_projects"
        self._llm_chat = llm_chat
        self._skill_store = skill_store
        self._lock = threading.RLock()
        self.projects_dir.mkdir(parents=True, exist_ok=True)

    def _project_dir(self, slug: str) -> Path:
        clean = _slugify(slug)
        return self.projects_dir / clean

    def _version_dirs(self, pdir: Path) -> list[Path]:
        vroot = pdir / ".versions"
        if not vroot.is_dir():
            return []
        return sorted(d for d in vroot.iterdir() if d.is_dir() and re.match(r"^v\d+$", d.name))

    def _snapshot(self, pdir: Path) -> None:
        existing_files = [
            f for f in pdir.rglob("*") if f.is_file() and ".versions" not in f.parts and f.name != "meta.json"
        ]
        if not existing_files:
            return
        vroot = pdir / ".versions"
        vroot.mkdir(parents=True, exist_ok=True)
        existing_vs = self._version_dirs(pdir)
        next_num = int(existing_vs[-1].name[1:]) + 1 if existing_vs else 1
        snap_dir = vroot / f"v{next_num:03d}"
        snap_dir.mkdir(parents=True, exist_ok=True)
        for src in existing_files:
            rel = src.relative_to(pdir)
            dst = snap_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        for old in self._version_dirs(pdir)[:-_MAX_VERSIONS]:
            shutil.rmtree(old, ignore_errors=True)

    def list_projects(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            for pdir in sorted(self.projects_dir.iterdir()):
                if not pdir.is_dir() or not (pdir / "index.html").is_file():
                    continue
                out.append(self._read_meta(pdir))
        return out

    def _read_meta(self, pdir: Path) -> dict[str, Any]:
        meta_path = pdir / "meta.json"
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    meta = raw
            except Exception:
                meta = {}
        html = (pdir / "index.html").read_text(encoding="utf-8", errors="replace") if (pdir / "index.html").is_file() else ""
        css = (pdir / "styles.css").read_text(encoding="utf-8", errors="replace") if (pdir / "styles.css").is_file() else ""
        files = sorted(
            f.relative_to(pdir).as_posix()
            for f in pdir.rglob("*")
            if f.is_file() and ".versions" not in f.parts and f.name != "meta.json"
        )
        return {
            "slug": pdir.name,
            "name": str(meta.get("name") or pdir.name),
            "summary": str(meta.get("summary") or ""),
            "updated_at": str(meta.get("updated_at") or ""),
            "versions": len(self._version_dirs(pdir)),
            "files": files,
            "audit": meta.get("audit") or audit_html(html, css),
            "preview_url": f"/preview/web/{pdir.name}/index.html",
        }

    def get_project(self, slug: str) -> dict[str, Any]:
        with self._lock:
            pdir = self._project_dir(slug)
            if not (pdir / "index.html").is_file():
                raise WebStudioError(f"projet_introuvable:{slug}")
            return self._read_meta(pdir)

    def resolve_preview_file(self, slug: str, subpath: str = "index.html") -> Path:
        pdir = self._project_dir(slug).resolve()
        if not pdir.is_dir():
            raise WebStudioError("projet_introuvable")
        rel = _validate_asset_path(subpath or "index.html")
        target = (pdir / rel).resolve()
        if not target.is_relative_to(pdir) or not target.is_file():
            raise WebStudioError("fichier_introuvable")
        return target

    async def generate_or_improve(
        self,
        prompt: str,
        *,
        slug: str | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        cleaned = (prompt or "").strip()
        if len(cleaned) < 4:
            raise WebStudioError("demande_trop_courte")
        if self._llm_chat is None:
            raise WebStudioError("llm_indisponible")

        eff_slug = _slugify(slug or name or cleaned[:32])
        pdir = self._project_dir(eff_slug)
        existing_context = ""
        if pdir.is_dir():
            parts = []
            for fname in ("index.html", "styles.css", "script.js"):
                fp = pdir / fname
                if fp.is_file():
                    parts.append(f"=== {fname} ===\n{fp.read_text(encoding='utf-8', errors='replace')[:12000]}")
            existing_context = "\n\n".join(parts)

        skill_block = ""
        if self._skill_store is not None:
            try:
                skill_block = self._skill_store.match_prompt_block(f"web design html css {cleaned}")
            except Exception:
                skill_block = ""

        sys_prompt = (
            "Tu es le Studio Web de Stanley. Génère ou améliore un site web moderne et responsif. "
            "Réponds UNIQUEMENT par un JSON valide :\n"
            '{"name": "Nom du projet", "summary": "Résumé court", "files": {"index.html": "...", "styles.css": "...", "script.js": "..."}}\n'
            "Contraintes : HTML5 sémantique avec lang=\"fr\", <title>, meta viewport, alt sur chaque image, "
            "CSS propre responsif (@media / grid / flex), aucune dépendance externe obligatoire, aucun secret."
        )
        if skill_block:
            sys_prompt += f"\n\n{skill_block}"
        user_msg = f"Demande : {cleaned}"
        if existing_context:
            user_msg += f"\n\nProjet existant à améliorer :\n{existing_context}"

        try:
            reply = await self._llm_chat(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}],
                temperature=0.3,
                max_tokens=4000,
            )
        except Exception as exc:
            raise WebStudioError(f"echec_llm:{exc}") from exc

        raw = reply.text if hasattr(reply, "text") else str(reply)
        out_name, summary, raw_files = _extract_web_payload(raw, name or eff_slug)

        validated: dict[str, str] = {}
        for rel, content in raw_files.items():
            clean_rel = _validate_asset_path(rel)
            if len(content.encode("utf-8")) > _MAX_FILE_BYTES:
                raise WebStudioError(f"fichier_trop_volumineux:{clean_rel}")
            if contains_secret(content):
                raise WebStudioError("secret_detecte")
            validated[clean_rel] = content
        if "index.html" not in validated:
            raise WebStudioError("index_html_manquant")

        with self._lock:
            pdir.mkdir(parents=True, exist_ok=True)
            self._snapshot(pdir)
            for rel, content in validated.items():
                dst = pdir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(content, encoding="utf-8")
            html_on_disk = (pdir / "index.html").read_text(encoding="utf-8", errors="replace") if (pdir / "index.html").is_file() else ""
            css_on_disk = (pdir / "styles.css").read_text(encoding="utf-8", errors="replace") if (pdir / "styles.css").is_file() else ""
            audit = audit_html(html_on_disk, css_on_disk)
            meta = {
                "name": out_name,
                "summary": summary,
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "audit": audit,
            }
            (pdir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            return self._read_meta(pdir)

    def rollback_project(self, slug: str) -> dict[str, Any]:
        with self._lock:
            pdir = self._project_dir(slug)
            versions = self._version_dirs(pdir)
            if not versions:
                raise WebStudioError("aucune_version_precedente")
            latest = versions[-1]
            # Supprime les fichiers courants hors .versions/meta.json avant restauration.
            for fp in list(pdir.rglob("*")):
                if fp.is_file() and ".versions" not in fp.parts and fp.name != "meta.json":
                    fp.unlink()
            for src in latest.rglob("*"):
                if src.is_file():
                    rel = src.relative_to(latest)
                    dst = pdir / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            shutil.rmtree(latest, ignore_errors=True)
            html = (pdir / "index.html").read_text(encoding="utf-8", errors="replace") if (pdir / "index.html").is_file() else ""
            css = (pdir / "styles.css").read_text(encoding="utf-8", errors="replace") if (pdir / "styles.css").is_file() else ""
            meta = self._read_meta(pdir)
            meta_obj = {
                "name": meta["name"],
                "summary": "Rollback version précédente",
                "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "audit": audit_html(html, css),
            }
            (pdir / "meta.json").write_text(json.dumps(meta_obj, ensure_ascii=False, indent=2), encoding="utf-8")
            return self._read_meta(pdir)

    def export_zip_bytes(self, slug: str) -> bytes:
        with self._lock:
            pdir = self._project_dir(slug)
            if not (pdir / "index.html").is_file():
                raise WebStudioError(f"projet_introuvable:{slug}")
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for fp in sorted(pdir.rglob("*")):
                    if fp.is_file() and ".versions" not in fp.parts and fp.name != "meta.json":
                        zf.write(fp, arcname=fp.relative_to(pdir).as_posix())
            return buf.getvalue()
