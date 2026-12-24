"""Fonctions intelligentes sur les notes (locales ou LLM existant).

- Tâches / listes : extraction déterministe hors-ligne, sans invention ;
- Résumé / reformulation / correction : via la chaîne LLM configurée, avec
  repli local explicite si aucun fournisseur n'est disponible ;
- Organisation : classement par mots-clés dans des dossiers locaux.
Aucune note ni image n'est envoyée à un tiers sans passer par le fournisseur
LLM déjà configuré par l'utilisateur (Groq/Gemini/Ollama).
"""

from __future__ import annotations

import re
from typing import Any

from ..config import Settings

TASK_RE = re.compile(
    r"\b(il faut|je dois|à faire|a faire|penser à|penser a|rappelle[- ]moi de|"
    r"n'oublie pas de|noublie pas de|prévoir|prevoir|acheter|appeler|envoyer|"
    r"finir|terminer|réserver|reserver|payer|rendez[- ]vous|rdv)\b",
    re.I,
)

FOLDERS_KEYWORDS: dict[str, tuple[str, ...]] = {
    "Courses": ("acheter", "courses", "lait", "pain", "magasin", "supermarché", "supermarche"),
    "Travail": ("travail", "projet", "réunion", "reunion", "client", "bureau", "code", "bug", "stanley"),
    "Santé": ("médecin", "medecin", "santé", "sante", "rdv", "rendez-vous", "pharmacie", "sport"),
    "Idées": ("idée", "idee", "concept", "projet futur", "peut-être", "peut-etre"),
}


def _split_lines(text: str) -> list[str]:
    parts: list[str] = []
    for line in re.split(r"[\n\r]+|(?<=[.!?;])\s+", text):
        clean = line.strip(" \t-•*•")
        if len(clean) >= 3:
            parts.append(clean)
    return parts


def extract_tasks(notes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extrait les phrases/actions des notes (déterministe, hors-ligne)."""
    tasks: list[dict[str, Any]] = []
    for note in notes:
        for line in _split_lines(str(note.get("content", ""))):
            if TASK_RE.search(line):
                tasks.append(
                    {
                        "note_id": note.get("id"),
                        "task": line[:300],
                        "folder": note.get("folder", "Général"),
                    }
                )
    return tasks


def suggest_folder(content: str) -> str:
    low = content.lower()
    for folder, words in FOLDERS_KEYWORDS.items():
        if any(w in low for w in words):
            return folder
    return "Général"


def organize_notes(store, *, apply: bool = True) -> dict[str, Any]:
    """Classe les notes par dossier thématique (local, réversible via update)."""
    notes = store.list_notes(500, extended=True)
    moves: list[dict[str, Any]] = []
    for note in notes:
        target = suggest_folder(str(note.get("content", "")))
        current = note.get("folder") or "Général"
        if target != current:
            moves.append({"id": note["id"], "from": current, "to": target, "content": note["content"][:80]})
            if apply:
                store.update_note(int(note["id"]), folder=target)
    return {"moves": moves, "applied": bool(apply), "total": len(notes)}


def local_summary(notes: list[dict[str, Any]]) -> str:
    if not notes:
        return "Aucune note à résumer."
    lines = [f"- {str(n.get('content', '')).strip()[:120]}" for n in notes[:5]]
    extra = f" (+{len(notes) - 5} autres)" if len(notes) > 5 else ""
    return f"Résumé local de {len(notes)} note(s){extra} :\n" + "\n".join(lines)


async def ai_note_action(
    action: str,
    notes: list[dict[str, Any]],
    llm_chat,
    settings: Settings | None = None,
    logger=None,
) -> dict[str, Any]:
    """Exécute résumé/reformulation/correction via LLM avec repli local clair."""
    action = action.strip().lower()
    if not notes:
        return {"ok": False, "error": "aucune_note", "text": "Aucune note à traiter."}
    if action == "tasks":
        tasks = extract_tasks(notes)
        return {"ok": True, "action": action, "tasks": tasks, "local": True, "count": len(tasks)}
    if action == "organize":
        return {"ok": True, "action": action, "local": True}
    text = "\n".join(str(n.get("content", "")) for n in notes[:20])
    prompts = {
        "summarize": "Résume ces notes personnelles en 2 à 4 phrases claires, en français, sans rien inventer.",
        "rephrase": "Reformule cette note en français, plus claire et concise, sans changer le sens.",
        "correct": "Corrige l'orthographe et la grammaire de cette note en français, sans changer le sens.",
    }
    prompt = prompts.get(action)
    if prompt is None:
        return {"ok": False, "error": f"action_inconnue:{action}"}
    try:
        reply = await llm_chat(
            [
                {"role": "system", "content": "Tu es Stanley, assistant local. Réponds en français, sans inventer."},
                {"role": "user", "content": f"{prompt}\n\nNotes :\n{text}"},
            ],
            logger=logger,
        )
        out = str(getattr(reply, "text", "") or "").strip()
        if out:
            return {
                "ok": True,
                "action": action,
                "text": out,
                "provider": getattr(reply, "provider", None),
                "model": getattr(reply, "model", None),
                "local": False,
            }
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.warning("Action IA notes %s impossible : %s", action, exc)
        return {
            "ok": False,
            "action": action,
            "error": "llm_indisponible",
            "text": "Le cerveau LLM est indisponible pour cette opération.",
            "fallback_text": local_summary(notes) if action == "summarize" else None,
        }
    return {"ok": False, "action": action, "error": "reponse_vide"}
