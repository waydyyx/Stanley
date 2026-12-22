"""Orchestrateur conversationnel de Stanley.

Priorité aux intentions locales (heure, date, notes, menu) : rapides, gratuites,
100 % hors-ligne. Tout le reste part dans la chaîne LLM
(Groq → Gemini → Ollama) avec le contexte des derniers échanges.

Les actions sensibles (suppression des notes) exigent une confirmation
explicite ; à ce stade aucune action destructive n'est exécutée sans elle.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Awaitable, Callable

from ..bus import EventBus
from ..controller import MenuController
from ..memory.store import MemoryStore
from .llm import LLMReply
from .llm.chain import chat_with_fallback

logger = logging.getLogger("stanley.assistant")

SYSTEM_PROMPT = (
    "Tu es Stanley, l'assistant personnel vocal de Dylan. Tu réponds toujours en français, "
    "de façon courte et naturelle à l'oral (1 à 3 phrases, pas de listes, pas de markdown, "
    "pas d'émojis). Tu vas droit au but. Si la question demande une action que tu ne peux "
    "pas faire, dis-le simplement. Tu peux mentionner que tu es Stanley quand on te demande "
    "ton nom."
)

CONTEXT_EXCHANGES = 5  # nombre d'échanges (question + réponse) envoyés au LLM

_RE_HOUR = re.compile(r"\b(quelle\s+heure|il\s+est\s+quelle\s+heure|l'heure\s*|donne[- ]moi\s+l'heure)\b", re.I)
_RE_DATE = re.compile(r"\b(quel\s+jour|on\s+est\s+quel\s+jour|quelle\s+date|date\s+du\s+jour)\b", re.I)
_RE_NOTE_ADD = re.compile(r"^(?:prends|ajoute|enregistre|note)\s+(?:une\s+note\s+|moi\s+|que\s+|bien\s+)?[,:«\s]*(.+)$", re.I | re.S)
_RE_NOTE_LIST = re.compile(r"\b(mes\s+notes|liste\s+(?:de\s+)?mes?\s+notes|quelles?\s+sont\s+mes\s+notes|lis\s+mes\s+notes)\b", re.I)
_RE_NOTE_DEL_ALL = re.compile(r"\b(supprime|efface|vide)\s+(?:toutes\s+)?mes\s+notes\b", re.I)
_RE_MENU_OPEN = re.compile(r"\b(ouvre|affiche|montre|affiche[- ]moi)\s+le\s+menu\b", re.I)
_RE_MENU_CLOSE = re.compile(r"\b(ferme|cache|ferme[- ]moi)\s+le\s+menu\b", re.I)
_RE_YES = re.compile(r"^\s*(oui|ouais|d'accord|ok|confirme|vas[- ]y|confirmer)\b", re.I)
_RE_NO = re.compile(r"^\s*(non|niet|annule|pas\s+maintenant|stop)\b", re.I)


@dataclass
class AssistantReply:
    text: str
    source: str  # "local" | "llm"
    action: str | None = None
    provider: str | None = None
    model: str | None = None
    latency_ms: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)


class Assistant:
    def __init__(
        self,
        store: MemoryStore,
        bus: EventBus,
        menu: MenuController,
        logger: logging.Logger | None = None,
        llm_chat: Callable[..., Awaitable[LLMReply]] | None = None,
    ) -> None:
        self.store = store
        self.bus = bus
        self.menu = menu
        self.log = logger or logging.getLogger("stanley.assistant")
        self.llm_chat = llm_chat or chat_with_fallback
        self._pending_action: str | None = None

    # ------------------------------------------------------------- haut niveau
    async def handle_text(self, text: str, *, source: str = "text") -> AssistantReply:
        text = (text or "").strip()
        if not text:
            return AssistantReply("Je n'ai rien entendu.", source="local")

        # Confirmation en attente ?
        if self._pending_action == "delete_notes":
            self._pending_action = None
            if _RE_YES.match(text):
                count = self.store.delete_all_notes()
                reply = AssistantReply(
                    f"C'est fait, j'ai supprimé tes {count} notes." if count else "Tu n'avais aucune note.",
                    source="local",
                    action="notes_deleted",
                )
            else:
                reply = AssistantReply("Très bien, j'ai annulé la suppression.", source="local", action="cancelled")
            return self._publish(text, reply, source)

        # Intentions locales
        local = self._try_local(text)
        if local is not None:
            return self._publish(text, local, source)

        # LLM avec contexte
        reply = await self._ask_llm(text)
        return self._publish(text, reply, source)

    # ------------------------------------------------------------------ local
    def _try_local(self, text: str) -> AssistantReply | None:
        if _RE_HOUR.search(text):
            now = datetime.now()
            return AssistantReply(f"Il est {now.strftime('%H h %M').replace(' 0', ' ')}.", source="local", action="time")
        if _RE_DATE.search(text):
            now = datetime.now()
            jour = now.strftime("%A %d %B %Y").lstrip()
            return AssistantReply(f"Nous sommes le {jour}.", source="local", action="date")
        m = _RE_NOTE_ADD.match(text)
        if m:
            note = m.group(1).strip().rstrip(".,;!")
            if len(note) >= 2:
                self.store.add_note(note)
                return AssistantReply(
                    f"Note enregistrée : {note}", source="local", action="note_added", data={"note": note}
                )
        if _RE_NOTE_DEL_ALL.search(text):
            count = self.store.stats()["notes"]
            if count == 0:
                return AssistantReply("Tu n'as aucune note à supprimer.", source="local", action="noop")
            self._pending_action = "delete_notes"
            return AssistantReply(
                f"Tu as {count} notes. Veux-tu vraiment toutes les supprimer ?",
                source="local",
                action="confirm_delete_notes",
            )
        if _RE_NOTE_LIST.search(text):
            notes = self.store.list_notes(5)
            if not notes:
                return AssistantReply("Tu n'as aucune note pour l'instant.", source="local", action="notes_list")
            contenu = " ; ".join(n["content"] for n in notes)
            plural = "s" if len(notes) > 1 else ""
            return AssistantReply(
                f"Ta{plural} dernière{plural} note{plural} : {contenu}.",
                source="local",
                action="notes_list",
                data={"notes": [n["content"] for n in notes]},
            )
        if _RE_MENU_OPEN.search(text):
            self.menu.open("voice")
            return AssistantReply("Voilà le menu.", source="local", action="menu_open")
        if _RE_MENU_CLOSE.search(text):
            self.menu.close("voice")
            return AssistantReply("Menu fermé.", source="local", action="menu_close")
        return None

    # -------------------------------------------------------------------- LLM
    def _context_messages(self, user_text: str) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        history = [
            m for m in self.store.recent_messages(CONTEXT_EXCHANGES * 2) if m["role"] in ("user", "assistant")
        ]
        for m in history:
            messages.append({"role": m["role"], "content": m["content"]})
        messages.append({"role": "user", "content": user_text})
        return messages

    async def _ask_llm(self, text: str) -> AssistantReply:
        import time as _time

        t0 = _time.perf_counter()
        try:
            reply = await self.llm_chat(self._context_messages(text), logger=self.log)
        except Exception as exc:  # noqa: BLE001
            self.log.error("LLM indisponible : %s", exc)
            return AssistantReply(
                "Désolé, je n'arrive pas à joindre mon cerveau pour l'instant.",
                source="llm",
                action="llm_error",
            )
        latency = (_time.perf_counter() - t0) * 1000.0
        return AssistantReply(
            reply.text.strip() or "Je n'ai rien à dire, bizarre.",
            source="llm",
            provider=reply.provider,
            model=reply.model,
            latency_ms=latency,
        )

    # ---------------------------------------------------------------- finalise
    def _publish(self, user_text: str, reply: AssistantReply, source: str) -> AssistantReply:
        """Mémorise l'échange et le publie sur le bus (UI, journal…)."""
        try:
            self.store.add_message("user", user_text)
            self.store.add_message(
                "assistant", reply.text, provider=reply.provider, model=reply.model, latency_ms=reply.latency_ms
            )
        except Exception as exc:  # noqa: BLE001
            self.log.warning("Mémoire indisponible : %s", exc)
        self.bus.publish(
            {
                "type": "assistant_reply",
                "text": reply.text,
                "source": source,
                "action": reply.action,
                "provider": reply.provider,
                "model": reply.model,
                "latency_ms": round(reply.latency_ms, 1),
                "data": reply.data,
            }
        )
        return reply
