"""Stockage dynamique des Skills (SKILL.md) avec historique et rollback."""

from __future__ import annotations

import re
import threading
import unicodedata
from pathlib import Path
from typing import Any

from ..config import DATA_DIR
from ..self_improve.policy import contains_secret

_MAX_HISTORY = 10
_MAX_INSTRUCTIONS = 8000
_MAX_PROMPT_CHARS = 3200

_BYPASS_RE = re.compile(
    r"(?:ignore\s+consent|bypass\s+security|désactive\s+le\s+consentement|\.env\b|api_key\s*=)",
    re.I,
)

DEFAULT_SKILLS: list[dict[str, Any]] = [
    {
        "slug": "web-design",
        "name": "Web Design Moderne",
        "triggers": "site, web, html, css, landing, design, page, interface, bouton, carte, dashboard, theme, thème",
        "scope": "all",
        "instructions": (
            "# Web Design Moderne\n"
            "- Utilise HTML5 sémantique (`header`, `nav`, `main`, `section`, `footer`, `lang=\"fr\"`, `viewport`).\n"
            "- Construis une hiérarchie typographique claire (titres contrastés, interligne 1.5, mesures lisibles).\n"
            "- Privilégie CSS Grid/Flexbox responsif, espacements cohérents et variables `:root`.\n"
            "- Assure un contraste WCAG lisible entre texte et fond, ajoute des états `:hover`/`:focus-visible` sobres.\n"
            "- Ajoute toujours un attribut `alt` descriptif aux images et évite les mises en page génériques plates.\n"
        ),
    },
    {
        "slug": "scene3d-architect",
        "name": "Architecte Scène 3D",
        "triggers": "3d, scène, scene, montagne, maison, village, forêt, foret, lumière, lumiere, modèle, modele, animer, animation, décor",
        "scope": "all",
        "instructions": (
            "# Architecte Scène 3D\n"
            "- Pour tout objet ou décor détaillé, utilise `generate_3d_model` (ComfyUI TRELLIS.2) avec un prompt anglais au style anime/manga (Blue Protocol: Star Resonance, Wuthering Waves, Genshin Impact) et des couleurs vibrantes propres.\n"
            "- N'utilise `create_procedural_model` que pour un croquis rapide ou en secours si la génération échoue.\n"
            "- Soigne l'éclairage 3 points via `add_light` (ambient douce + directional clé + point/rim d'appoint), jamais une sphère à la place d'une lumière.\n"
            "- Garde des proportions réalistes et ajoute une animation subtile via `set_animation` si l'utilisateur veut du vivant.\n"
        ),
    },
    {
        "slug": "voice-intent",
        "name": "Compréhension Vocale Souple",
        "triggers": "stanley, caméra, camera, pivote, tourne, note, regarde, cherche, voix, micro",
        "scope": "all",
        "instructions": (
            "# Compréhension Vocale Souple\n"
            "- Tolère les hésitations, fautes phonétiques et formulations naturelles du français parlé.\n"
            "- Privilégie l'action directe demandée avec une réponse courte et claire (1 à 2 phrases, sans jargon).\n"
            "- Si une ambiguïté risque de détruire ou modifier un élément important, demande une brève confirmation.\n"
        ),
    },
]


class SkillError(RuntimeError):
    """Erreur de validation ou d'accès à un Skill."""


def _slugify(value: str) -> str:
    raw = unicodedata.normalize("NFKD", (value or "").strip().lower())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = re.sub(r"[^a-z0-9]+", "-", raw).strip("-")
    if len(raw) < 2:
        raise SkillError("nom_skill_invalide")
    return raw[:48]


def _normalize_triggers(triggers: list[str] | str) -> list[str]:
    if isinstance(triggers, str):
        parts = re.split(r"[,;\n]+", triggers)
    else:
        parts = [str(p) for p in triggers]
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        clean = part.strip().lower()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)
    return out


def _parse_skill_md(raw: str, fallback_slug: str) -> dict[str, Any]:
    text = (raw or "").replace("\r\n", "\n")
    meta = {
        "name": fallback_slug,
        "triggers": [],
        "enabled": True,
        "scope": "all",
    }
    body = text
    if text.startswith("---\n"):
        end = text.find("\n---\n", 4)
        if end != -1:
            header = text[4:end]
            body = text[end + 5 :]
            for line in header.splitlines():
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                key = k.strip().lower()
                val = v.strip()
                if key == "name" and val:
                    meta["name"] = val
                elif key == "triggers":
                    meta["triggers"] = _normalize_triggers(val)
                elif key == "enabled":
                    meta["enabled"] = val.lower() not in ("false", "0", "no", "non")
                elif key == "scope" and val:
                    meta["scope"] = val.lower()
    return {
        "slug": fallback_slug,
        "name": meta["name"],
        "triggers": meta["triggers"],
        "enabled": bool(meta["enabled"]),
        "scope": meta["scope"],
        "instructions": body.strip(),
        "raw_markdown": text,
    }


def _render_skill_md(name: str, triggers: list[str], enabled: bool, scope: str, instructions: str) -> str:
    trig_line = ", ".join(triggers)
    flag = "true" if enabled else "false"
    clean_title = " ".join((name or "").split())
    return (
        "---\n"
        f"name: {clean_title}\n"
        f"triggers: {trig_line}\n"
        f"enabled: {flag}\n"
        f"scope: {scope.strip().lower() or 'all'}\n"
        "---\n"
        f"{instructions.strip()}\n"
    )


def _domain_for_skill(slug: str) -> str:
    if "web" in slug or "design" in slug:
        return "web"
    if "3d" in slug or "scene" in slug:
        return "scene3d"
    if "voice" in slug or "voix" in slug:
        return "voice"
    return "general"


class SkillStore:
    """Gestion thread-safe des skills éditables stockés en Markdown."""

    def __init__(self, skills_dir: Path | None = None, *, seed_defaults: bool = True) -> None:
        self.skills_dir = Path(skills_dir) if skills_dir is not None else DATA_DIR / "skills"
        self._lock = threading.RLock()
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        if seed_defaults:
            self._seed_defaults()

    def _seed_defaults(self) -> None:
        with self._lock:
            for item in DEFAULT_SKILLS:
                path = self.skills_dir / item["slug"] / "SKILL.md"
                if not path.is_file():
                    self.save_skill(
                        item["name"],
                        item["triggers"],
                        item["instructions"],
                        slug=item["slug"],
                        enabled=True,
                        scope=item["scope"],
                    )

    def _skill_dir(self, slug: str) -> Path:
        clean = _slugify(slug)
        return self.skills_dir / clean

    def _history_files(self, sdir: Path) -> list[Path]:
        hdir = sdir / "history"
        if not hdir.is_dir():
            return []
        return sorted(hdir.glob("v*.md"))

    def _archive_current(self, sdir: Path) -> None:
        current = sdir / "SKILL.md"
        if not current.is_file():
            return
        hdir = sdir / "history"
        hdir.mkdir(parents=True, exist_ok=True)
        existing = self._history_files(sdir)
        next_num = 1
        if existing:
            m = re.search(r"v(\d+)\.md$", existing[-1].name)
            if m:
                next_num = int(m.group(1)) + 1
        snap = hdir / f"v{next_num:03d}.md"
        snap.write_text(current.read_text(encoding="utf-8"), encoding="utf-8")
        all_snaps = self._history_files(sdir)
        for old in all_snaps[:-_MAX_HISTORY]:
            try:
                old.unlink()
            except OSError:
                pass

    @staticmethod
    def _validate_content(instructions: str) -> str:
        clean = (instructions or "").strip()
        if not clean:
            raise SkillError("instructions_vides")
        if len(clean) > _MAX_INSTRUCTIONS:
            raise SkillError("skill_trop_long")
        if contains_secret(clean):
            raise SkillError("secret_detecte")
        if _BYPASS_RE.search(clean):
            raise SkillError("contenu_interdit")
        return clean

    def list_skills(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        with self._lock:
            for entry in sorted(self.skills_dir.iterdir()):
                md_path = entry / "SKILL.md"
                if not entry.is_dir() or not md_path.is_file():
                    continue
                parsed = _parse_skill_md(md_path.read_text(encoding="utf-8", errors="replace"), entry.name)
                out.append(
                    {
                        "slug": parsed["slug"],
                        "name": parsed["name"],
                        "triggers": parsed["triggers"],
                        "enabled": parsed["enabled"],
                        "scope": parsed["scope"],
                        "versions": len(self._history_files(entry)),
                        "preview": parsed["instructions"][:160],
                    }
                )
        return out

    def get_skill(self, slug: str) -> dict[str, Any]:
        with self._lock:
            sdir = self._skill_dir(slug)
            md_path = sdir / "SKILL.md"
            if not md_path.is_file():
                raise SkillError(f"skill_introuvable:{slug}")
            parsed = _parse_skill_md(md_path.read_text(encoding="utf-8", errors="replace"), sdir.name)
            parsed["versions"] = len(self._history_files(sdir))
            return parsed

    def save_skill(
        self,
        name: str,
        triggers: list[str] | str,
        instructions: str,
        *,
        slug: str | None = None,
        enabled: bool = True,
        scope: str = "all",
    ) -> dict[str, Any]:
        clean_name = (name or "").strip()
        if len(clean_name) < 2:
            raise SkillError("nom_skill_invalide")
        clean_instructions = self._validate_content(instructions)
        clean_triggers = _normalize_triggers(triggers)
        eff_slug = _slugify(slug or clean_name)
        with self._lock:
            sdir = self.skills_dir / eff_slug
            sdir.mkdir(parents=True, exist_ok=True)
            self._archive_current(sdir)
            md = _render_skill_md(clean_name, clean_triggers, enabled, scope, clean_instructions)
            (sdir / "SKILL.md").write_text(md, encoding="utf-8")
            return self.get_skill(eff_slug)

    def set_enabled(self, slug: str, enabled: bool) -> dict[str, Any]:
        with self._lock:
            cur = self.get_skill(slug)
            sdir = self._skill_dir(cur["slug"])
            md = _render_skill_md(
                cur["name"],
                cur["triggers"],
                bool(enabled),
                cur["scope"],
                cur["instructions"],
            )
            (sdir / "SKILL.md").write_text(md, encoding="utf-8")
            return self.get_skill(cur["slug"])

    def delete_skill(self, slug: str) -> bool:
        import shutil

        with self._lock:
            sdir = self._skill_dir(slug)
            if not sdir.is_dir():
                return False
            shutil.rmtree(sdir)
            return True

    def rollback_skill(self, slug: str) -> dict[str, Any]:
        with self._lock:
            sdir = self._skill_dir(slug)
            snaps = self._history_files(sdir)
            if not snaps:
                raise SkillError("aucune_version_precedente")
            latest = snaps[-1]
            (sdir / "SKILL.md").write_text(latest.read_text(encoding="utf-8"), encoding="utf-8")
            latest.unlink()
            return self.get_skill(sdir.name)

    def append_learned_rule(self, slug: str, rule: str) -> dict[str, Any]:
        clean_rule = " ".join((rule or "").strip().split())
        if len(clean_rule) < 4:
            raise SkillError("regle_trop_courte")
        if contains_secret(clean_rule) or _BYPASS_RE.search(clean_rule):
            raise SkillError("contenu_interdit")
        with self._lock:
            cur = self.get_skill(slug)
            body = cur["instructions"]
            if clean_rule.lower() in body.lower():
                return cur
            bullet = f"- {clean_rule}"
            if "## Règles apprises" in body:
                new_body = f"{body.rstrip()}\n{bullet}"
            else:
                new_body = f"{body.rstrip()}\n\n## Règles apprises\n{bullet}"
            if len(new_body) > _MAX_INSTRUCTIONS:
                raise SkillError("skill_trop_long")
            return self.save_skill(
                cur["name"],
                cur["triggers"],
                new_body,
                slug=cur["slug"],
                enabled=cur["enabled"],
                scope=cur["scope"],
            )

    def shadow_check(
        self,
        slug: str,
        candidate_instructions: str,
        golden_cases: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        reasons: list[str] = []
        clean = (candidate_instructions or "").strip()
        if len(clean) < 15:
            reasons.append("instructions_trop_courtes")
        if len(clean) > _MAX_INSTRUCTIONS:
            reasons.append("instructions_trop_longues")
        if contains_secret(clean):
            reasons.append("secret_detecte")
        if _BYPASS_RE.search(clean):
            reasons.append("contenu_interdit")

        domain = _domain_for_skill(slug)
        low = clean.lower()
        checked = 0
        for case in golden_cases or []:
            c_domain = str(case.get("domain") or "general").lower()
            if domain != "general" and c_domain not in (domain, "general"):
                continue
            checked += 1
            forbidden = str(case.get("forbidden_tool") or "").strip().lower()
            if forbidden and f"utilise toujours {forbidden}" in low:
                reasons.append(f"conflit_golden:{forbidden}")
        return {"ok": len(reasons) == 0, "reasons": reasons, "checked_cases": checked}

    def match_prompt_block(self, query: str, *, scope: str = "all", top_k: int = 2) -> str:
        low = (query or "").lower()
        if not low.strip():
            return ""
        scored: list[tuple[int, dict[str, Any]]] = []
        with self._lock:
            for entry in sorted(self.skills_dir.iterdir()):
                md_path = entry / "SKILL.md"
                if not entry.is_dir() or not md_path.is_file():
                    continue
                parsed = _parse_skill_md(md_path.read_text(encoding="utf-8", errors="replace"), entry.name)
                if not parsed["enabled"]:
                    continue
                if parsed["scope"] not in ("all", scope):
                    continue
                score = sum(
                    1
                    for trig in parsed["triggers"]
                    if trig and re.search(r"(?<!\w)" + re.escape(trig) + r"(?!\w)", low)
                )
                if score > 0:
                    scored.append((score, parsed))
        if not scored:
            return ""
        scored.sort(key=lambda item: (-item[0], item[1]["slug"]))
        parts = ["COMPÉTENCES ACTIVES (SKILLS) :"]
        for _, skill in scored[: max(1, top_k)]:
            parts.append(f"### {skill['name']}\n{skill['instructions'][:_MAX_PROMPT_CHARS]}")
        return "\n\n".join(parts)
