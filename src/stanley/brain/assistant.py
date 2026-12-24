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
_RE_LOOK_AT_ME = re.compile(
    r"\b(regarde[- ]?moi|oriente\s+(?:la\s+)?cam[ée]ra\s+vers\s+moi|cadre\s+mon\s+visage|"
    r"(?:re)?trouve[- ]?moi|centre[- ]?moi|tourne[- ]?toi\s+vers\s+moi|suis[- ]?moi|"
    r"garde\s+un\s+oeil\s+sur\s+moi|ne\s+me\s+perds\s+pas\s+de\s+vue)\b",
    re.I,
)
_RE_NOTE_SEARCH = re.compile(
    r"\b(?:retrouve|recherche|cherche|trouve|qu['’]est[- ]ce\s+que\s+j['’]ai\s+not[ée])\s+"
    r"(?:ma\s+|mes\s+|la\s+|une\s+)?notes?\s*(?:sur|à\s+propos\s+de|a\s+propos\s+de|concernant|avec)?\s*(.*)$",
    re.I | re.S,
)
_RE_NOTE_SEARCH2 = re.compile(
    r"\b(?:cherche|retrouve|recherche)\s+dans\s+(?:mes\s+)?notes\s+(.*)$", re.I | re.S
)
_RE_NOTE_FOLDER = re.compile(
    r"\b(?:quelles?\s+(?:sont\s+)?(?:mes\s+)?notes|liste\s+(?:les\s+|mes\s+)?notes|mes\s+notes)\s+"
    r"(?:du\s+|dans\s+le\s+|dans\s+le\s+dossier\s+|du\s+dossier\s+)?(?:dossier\s+)?([\wÀ-ÿ' -]+)$",
    re.I,
)
_RE_NOTE_DEL_ONE = re.compile(
    r"\b(?:supprime|efface)\s+la\s+note\s+(?:sur|à\s+propos\s+de|a\s+propos\s+de|concernant|intitul[ée]e?)\s+(.+)$",
    re.I | re.S,
)
_RE_NOTE_AI = re.compile(
    r"\b(r[ée]sume|r[ée]sumer|synth[èe]se)\s+(?:de\s+)?(?:toutes\s+)?mes\s+notes\b|"
    r"\b(r[ée]sum[ée])\b.*\bnotes?\b",
    re.I,
)
_RE_NOTE_REPHRASE = re.compile(r"\b(reformule|reformuler|r[ée][ée]cris|rephrase)\b.*\bnotes?\b|\b(reformule|reformuler)\s+(?:la\s+|ma\s+)?derni[èe]re\s+note\b", re.I)
_RE_NOTE_CORRECT = re.compile(r"\b(corrige|corriger|correction)\b.*\bnotes?\b|\b(corrige|corriger)\s+(?:la\s+|ma\s+)?derni[èe]re\s+note\b", re.I)
_RE_NOTE_ORGANIZE = re.compile(r"\b(organise|ranger|classe|trie)\s+(?:toutes\s+)?(?:mes\s+|les\s+)?notes\b", re.I)
_RE_NOTE_TASKS = re.compile(r"\b(extrais|extraire|liste|quelles?\s+sont|montre[- ]moi)\s+(?:les\s+|mes\s+)?t[âa]ches\b|\bmes\s+t[âa]ches\b", re.I)
_RE_NOTE_TASK_NOTE = re.compile(r"\b(cr[ée]e|fais|g[ée]n[èe]re)\s+(?:une\s+)?(?:liste|note)\s+de\s+t[âa]ches\b", re.I)
_RE_SCENE_UNDO = re.compile(r"^\s*(annule|annuler|d[ée]fais|reviens\s+[àa]\s+la\s+version\s+pr[ée]c[ée]dente|retour\s+arri[èe]re)\b.*$", re.I)
_RE_SCENE_REDO = re.compile(r"^\s*(r[ée]tablis|r[ée]tablir|refais|refaire|annule\s+l['’]annulation)\b.*$", re.I)
_RE_SCENE_SAVE = re.compile(r"^\s*(?:sauvegarde|enregistre|sauve)\s+(?:la\s+)?sc[èe]ne(?:\s+(?:sous\s+le\s+nom|nomm[ée]e?|comme)?\s*(.+))?$", re.I)
_RE_SCENE_LOAD = re.compile(r"^\s*(?:charge|ouvre|restaure)\s+(?:la\s+)?sc[èe]ne\s+(.+)$", re.I)
_RE_SCENE_NEW = re.compile(r"^\s*(?:nouvelle\s+sc[èe]ne|c[ée]e\s+une\s+nouvelle\s+sc[èe]ne)\b", re.I)
_RE_SCENE_DELETE = re.compile(r"^\s*(?:supprime|efface|enl[èe]ve|retire)\s+(?:l['’]objet\s+)?s[ée]lectionn[ée]?\b", re.I)
_RE_SCENE_CLEAR = re.compile(
    r"^\s*(?:vide|efface|supprime|enl[èe]ve)\s+(?:(?:toute|tous)\s+)?(?:la\s+)?sc[èe]ne\b|"
    r"^\s*(?:supprime|efface|enl[èe]ve)\s+tous\s+les\s+objets\b",
    re.I,
)
_RE_SCENE_DELETE_NAMED = re.compile(
    r"^\s*(?:supprime|efface|enl[èe]ve|retire)\s+(?:l['’]objet\s+)?(.+?)\s*$",
    re.I,
)
_RE_SCENE_SELECT = re.compile(
    r"^\s*(?:s[ée]lectionne|choisis|pointe|prends)\s+(?:l['’]objet\s+)?(.+?)\s*$",
    re.I,
)
_RE_SCENE_SCALE_UP = re.compile(
    r"^\s*(?:agrandis|agrandir|grossis|augmente)\s+(?:la\s+taille\s+(?:de|du|des)\s+)?(.+?)\s*$",
    re.I,
)
_RE_SCENE_SCALE_DOWN = re.compile(
    r"^\s*(?:r[ée]duis|r[ée]duire|rapetisse|rapetisser|diminue|r[ée]tr[ée]cis)\s+(?:la\s+taille\s+(?:de|du|des)\s+)?(.+?)\s*$",
    re.I,
)
_RE_SCENE_ROTATE = re.compile(
    r"^\s*(?:tourne|pivote|fais\s+tourner|fais\s+pivoter)\s+(.+?)\s+(?:de|d['’])\s*(-?\d+(?:[.,]\d+)?)\s*(?:degr[ée]s?|°)?\s*$",
    re.I,
)
_RE_SCENE_COLOR = re.compile(
    r"^\s*(?:change|mets|colore)\s+(?:la\s+couleur\s+)?(?:de\s+)?(?:l['’]objet\s+)?(.+?)\s+en\s+([a-zàâçéèêëîïôûùüÿœ]+)\s*$",
    re.I,
)
_RE_SCENE_MODE = re.compile(r"^\s*(?:passe|mets|mode)\s+(?:en\s+)?mode\s+(lab|ar\s*cam[ée]ra|ar\s*cam|ar\s*[ée]cran|ar\s*screen)\b", re.I)


@dataclass
class AssistantReply:
    text: str
    source: str  # "local" | "llm"
    action: str | None = None
    provider: str | None = None
    model: str | None = None
    latency_ms: float = 0.0
    data: dict[str, Any] = field(default_factory=dict)


_RE_VOIR = re.compile(r"\b(qu.est-ce.que.tu.vois|d.cris.ce.que.tu.vois|regarde.autour|analyse.l.environnement|que vois-tu)\b", re.I)


class Assistant:
    def __init__(
        self,
        store: MemoryStore,
        bus: EventBus,
        menu: MenuController,
        logger: logging.Logger | None = None,
        llm_chat: Callable[..., Awaitable[LLMReply]] | None = None,
        vision_active=None,  # stanley.vision.vlm.VisionActive
        agent=None,  # stanley.agent.loop.StanleyAgent
        activity_hook: Callable[[], None] | None = None,
        gaze=None,  # stanley.vision.gaze.GazeController
        scene=None,  # stanley.scene3d.store.SceneStore
        scene_library=None,  # stanley.scene3d.store.SceneLibrary
    ) -> None:
        self.store = store
        self.bus = bus
        self.menu = menu
        self.log = logger or logging.getLogger("stanley.assistant")
        self.llm_chat = llm_chat or chat_with_fallback
        self._pending_action: str | None = None
        self._pending_note_id: int | None = None
        self._vision_active = vision_active
        self.agent = agent
        self._activity_hook = activity_hook
        self._gaze = gaze
        self._scene = scene
        self._scene_library = scene_library

    def _notify_activity(self) -> None:
        if self._activity_hook is not None:
            try:
                self._activity_hook()
            except Exception:
                pass

    # ------------------------------------------------------------- haut niveau
    async def handle_text(self, text: str, *, source: str = "text") -> AssistantReply:
        text = (text or "").strip()
        self._notify_activity()
        if not text:
            return AssistantReply("Je n'ai rien entendu.", source="local")

        # Confirmation en attente ?
        if self._pending_action in ("delete_notes", "delete_note", "clear_scene"):
            action = self._pending_action
            note_id = self._pending_note_id
            self._pending_action = None
            self._pending_note_id = None
            if _RE_YES.match(text):
                if action == "clear_scene" and self._scene is not None:
                    try:
                        state = self._scene.reset(scene_name=self._scene.state().get("scene") or "scene")
                        reply = AssistantReply(
                            "Scène vidée. Dis « annule » pour la restaurer.",
                            source="local",
                            action="scene_cleared",
                            data={"state": state},
                        )
                    except Exception:  # noqa: BLE001
                        reply = AssistantReply("Impossible de vider la scène.", source="local", action="noop")
                elif action == "delete_note" and note_id is not None:
                    ok = self.store.delete_note(note_id)
                    reply = AssistantReply(
                        "Note supprimée." if ok else "Cette note n'existe déjà plus.",
                        source="local",
                        action="note_deleted" if ok else "noop",
                        data={"note_id": note_id},
                    )
                    self.bus.publish({"type": "notes_updated"})
                else:
                    count = self.store.delete_all_notes()
                    reply = AssistantReply(
                        f"C'est fait, j'ai supprimé tes {count} notes." if count else "Tu n'avais aucune note.",
                        source="local",
                        action="notes_deleted",
                    )
            else:
                reply = AssistantReply("Très bien, j'ai annulé la suppression.", source="local", action="cancelled")
            return self._publish(text, reply, source)

        # Regarde-moi : recherche visuelle + centrage caméra (thread séparé pour
        # ne pas bloquer la boucle asyncio pendant les mouvements PTZ).
        if _RE_LOOK_AT_ME.search(text):
            reply = await self._look_at_user()
            return self._publish(text, reply, source)

        # Notes : actions IA / tâches / organisation (asynchrones pour le LLM)
        ai_reply = await self._try_notes_ai(text)
        if ai_reply is not None:
            return self._publish(text, ai_reply, source)

        # Intentions locales
        local = self._try_local(text)
        if local is not None:
            return self._publish(text, local, source)

        # Agent outillé (perception, mémoire, caméra) sinon LLM avec contexte
        if self.agent is not None:
            reply = await self._ask_agent(text)
        else:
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
        m_folder = _RE_NOTE_FOLDER.search(text) if ("dossier" in text.lower() or text.lower().startswith("mes notes ")) else None
        if m_folder:
            folder = m_folder.group(1).strip(" ?!.,;\"'«»")
            if folder:
                notes = self.store.list_notes(10, folder=folder, extended=True)
                if not notes:
                    return AssistantReply(
                        f"Aucune note dans le dossier « {folder} ».",
                        source="local",
                        action="notes_folder",
                        data={"folder": folder, "notes": []},
                    )
                contenu = " ; ".join(n["content"] for n in notes[:5])
                return AssistantReply(
                    f"{len(notes)} note(s) dans « {folder} » : {contenu}.",
                    source="local",
                    action="notes_folder",
                    data={"folder": folder, "notes": notes},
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

        # ------------------------------------------------------- notes avancées
        m_folder = _RE_NOTE_FOLDER.search(text) if ("dossier" in text.lower() or text.lower().startswith("mes notes ")) else None
        if m_folder:
            folder = m_folder.group(1).strip(" ?!.,;\"'«»")
            if folder:
                notes = self.store.list_notes(10, folder=folder, extended=True)
                if not notes:
                    return AssistantReply(
                        f"Aucune note dans le dossier « {folder} ».",
                        source="local",
                        action="notes_folder",
                        data={"folder": folder, "notes": []},
                    )
                contenu = " ; ".join(n["content"] for n in notes[:5])
                return AssistantReply(
                    f"{len(notes)} note(s) dans « {folder} » : {contenu}.",
                    source="local",
                    action="notes_folder",
                    data={"folder": folder, "notes": notes},
                )
        m_search = _RE_NOTE_SEARCH.search(text) or _RE_NOTE_SEARCH2.search(text)
        if m_search:
            query = m_search.group(1).strip(" ?!.,;\"'«»")
            if len(query) >= 2:
                notes = self.store.search_notes(query, limit=5)
                if not notes:
                    return AssistantReply(
                        f"Je n'ai aucune note qui parle de « {query} ».",
                        source="local",
                        action="notes_search",
                        data={"query": query, "notes": []},
                    )
                summary = " ; ".join(f"{n['content']} [{n.get('folder', 'Général')}]" for n in notes[:3])
                return AssistantReply(
                    f"J'ai trouvé {len(notes)} note(s) sur « {query} » : {summary}",
                    source="local",
                    action="notes_search",
                    data={"query": query, "notes": notes},
                )
        m_del = _RE_NOTE_DEL_ONE.search(text)
        if m_del:
            query = m_del.group(1).strip(" ?!.,;\"'«»")
            matches = self.store.search_notes(query, limit=3)
            if not matches:
                return AssistantReply(f"Je ne trouve aucune note sur « {query} ».", source="local", action="noop")
            if len(matches) > 1 and float(matches[0].get("_score", 0)) == float(matches[1].get("_score", 0)):
                pass
            target = matches[0]
            self._pending_action = "delete_note"
            self._pending_note_id = int(target["id"])
            return AssistantReply(
                f"Note trouvée : « {target['content'][:100]} ». Veux-tu vraiment la supprimer ?",
                source="local",
                action="confirm_delete_note",
                data={"note_id": target["id"]},
            )
        m_folder_list = re.search(r"\b(liste|quelles?\s+sont)?\s*(?:mes\s+)?dossiers\s*(?:de\s+notes)?\b", text, re.I)
        if m_folder_list and "dossier" in text.lower():
            folders = self.store.list_folders()
            if not folders:
                return AssistantReply("Tu n'as encore aucun dossier de notes.", source="local", action="notes_folders")
            listing = ", ".join(f"{f['name']} ({f['count']})" for f in folders)
            return AssistantReply(f"Tes dossiers : {listing}.", source="local", action="notes_folders", data={"folders": folders})

        # --------------------------------------------------------- scène 3D
        if _RE_SCENE_SAVE.search(text):
            if self._scene_library is None:
                return AssistantReply("La scène 3D n'est pas disponible.", source="local", action="scene_unavailable")
            m = _RE_SCENE_SAVE.search(text)
            name = (m.group(1) or "").strip() if m else ""
            result = self._scene_library.save_scene(name or None)
            self.bus.publish({"type": "scenes_updated"})
            return AssistantReply(
                f"Scène sauvegardée sous « {result['scene']} » ({result['objects']} objets).",
                source="local",
                action="scene_saved",
                data=result,
            )
        if _RE_SCENE_LOAD.search(text):
            if self._scene_library is None:
                return AssistantReply("La scène 3D n'est pas disponible.", source="local", action="scene_unavailable")
            m = _RE_SCENE_LOAD.search(text)
            name = (m.group(1) or "").strip(" ?!.,;\"'«»") if m else ""
            try:
                result = self._scene_library.load_scene(name)
            except Exception as exc:  # noqa: BLE001
                return AssistantReply(
                    f"Je ne trouve pas la scène « {name} ».", source="local", action="scene_load_error", data={"error": str(exc)}
                )
            self.bus.publish({"type": "scenes_updated"})
            return AssistantReply(
                f"Scène « {result['scene']} » chargée ({result['objects']} objets).",
                source="local",
                action="scene_loaded",
                data=result,
            )
        if self._scene is not None:
            if _RE_SCENE_NEW.search(text):
                state = self._scene.reset(scene_name="scene")
                return AssistantReply("Nouvelle scène vide créée.", source="local", action="scene_new", data={"state": state})
            if _RE_SCENE_UNDO.search(text):
                try:
                    state = self._scene.undo()
                    op = state.get("last_operation")
                    return AssistantReply(f"Annulé (dernière action : {op}).", source="local", action="scene_undo")
                except Exception:  # noqa: BLE001
                    return AssistantReply("Il n'y a aucune action à annuler.", source="local", action="noop")
            if _RE_SCENE_REDO.search(text):
                try:
                    self._scene.redo()
                    return AssistantReply("Action rétablie.", source="local", action="scene_redo")
                except Exception:  # noqa: BLE001
                    return AssistantReply("Il n'y a aucune action à rétablir.", source="local", action="noop")
            if _RE_SCENE_CLEAR.search(text):
                try:
                    count = len(self._scene.state().get("objects") or [])
                except Exception:  # noqa: BLE001
                    count = 0
                if count == 0:
                    return AssistantReply("La scène est déjà vide.", source="local", action="noop")
                self._pending_action = "clear_scene"
                return AssistantReply(
                    f"La scène contient {count} objet(s). Veux-tu vraiment tout supprimer ?",
                    source="local",
                    action="confirm_clear_scene",
                    data={"count": count},
                )
            if _RE_SCENE_DELETE.search(text):
                if self._scene.state().get("selected_id") is None:
                    return AssistantReply("Aucun objet n'est sélectionné.", source="local", action="noop")
                try:
                    self._scene.delete_object()
                    return AssistantReply("Objet sélectionné supprimé.", source="local", action="scene_object_deleted")
                except Exception:  # noqa: BLE001
                    return AssistantReply("Impossible de supprimer l'objet sélectionné.", source="local", action="noop")

            def _scene_error(exc: Exception, target: str) -> AssistantReply:
                msg = str(exc)
                if msg.startswith("objet_ambigu"):
                    return AssistantReply(
                        "Plusieurs objets correspondent. Précise lequel tu veux.",
                        source="local",
                        action="scene_object_ambiguous",
                        data={"error": msg, "target": target},
                    )
                if msg.startswith("objet_introuvable") or msg == "scene_vide":
                    return AssistantReply(
                        f"Je ne trouve pas « {target} » dans la scène.",
                        source="local",
                        action="scene_object_not_found",
                        data={"error": msg, "target": target},
                    )
                return AssistantReply(
                    "Je n'ai pas pu appliquer cette action sur la scène.",
                    source="local",
                    action="scene_error",
                    data={"error": msg, "target": target},
                )

            m_named_delete = _RE_SCENE_DELETE_NAMED.search(text)
            if m_named_delete:
                target = m_named_delete.group(1).strip(" ?!.,;\"'«»")
                if target and not target.startswith("la scène"):
                    try:
                        self._scene.delete_object(name=target)
                        return AssistantReply(
                            f"J'ai supprimé « {target} ». Dis « annule » pour le restaurer.",
                            source="local",
                            action="scene_object_deleted",
                            data={"target": target},
                        )
                    except Exception as exc:  # noqa: BLE001
                        return _scene_error(exc, target)

            m_scale_up = _RE_SCENE_SCALE_UP.search(text)
            m_scale_down = _RE_SCENE_SCALE_DOWN.search(text)
            if m_scale_up or m_scale_down:
                match = m_scale_up or m_scale_down
                target = str(match.group(1)).strip(" ?!.,;\"'«»")
                factor = 1.25 if m_scale_up else 0.8
                try:
                    result = self._scene.scale_object(name=target, factor=factor)
                    objects = result.get("objects") or []
                    name = objects[0].get("name") if objects else target
                    verb = "agrandi" if m_scale_up else "réduit"
                    return AssistantReply(
                        f"J'ai {verb} « {name} ».",
                        source="local",
                        action="scene_object_scaled",
                        data={"target": target, "factor": factor},
                    )
                except Exception as exc:  # noqa: BLE001
                    return _scene_error(exc, target)

            m_rotate = _RE_SCENE_ROTATE.search(text)
            if m_rotate:
                target = m_rotate.group(1).strip(" ?!.,;\"'«»")
                raw_deg = m_rotate.group(2).replace(",", ".")
                try:
                    deg = float(raw_deg)
                except ValueError:
                    deg = 90.0
                try:
                    result = self._scene.rotate_object(name=target, axis="y", degrees=deg)
                    objects = result.get("objects") or []
                    name = objects[0].get("name") if objects else target
                    return AssistantReply(
                        f"J'ai tourné « {name} » de {deg:g} degrés autour de l'axe vertical.",
                        source="local",
                        action="scene_object_rotated",
                        data={"target": target, "degrees": deg, "axis": "y"},
                    )
                except Exception as exc:  # noqa: BLE001
                    return _scene_error(exc, target)

            m_select = _RE_SCENE_SELECT.search(text)
            if m_select and not _RE_SCENE_DELETE.search(text):
                target = m_select.group(1).strip(" ?!.,;\"'«»")
                try:
                    result = self._scene.select_object(name=target)
                    selected = result.get("selected") or {}
                    return AssistantReply(
                        f"J'ai sélectionné « {selected.get('name', target)} ».",
                        source="local",
                        action="scene_object_selected",
                        data={"target": target, "id": selected.get("id")},
                    )
                except Exception as exc:  # noqa: BLE001
                    return _scene_error(exc, target)

            m_color = _RE_SCENE_COLOR.search(text)
            if m_color:
                target = m_color.group(1).strip(" ?!.,;\"'«»")
                color = m_color.group(2).strip()
                try:
                    result = self._scene.set_material(name=target, color=color)
                    objects = result.get("objects") or []
                    name = objects[0].get("name") if objects else target
                    return AssistantReply(
                        f"J'ai changé la couleur de « {name} » en {color}.",
                        source="local",
                        action="scene_object_colored",
                        data={"target": target, "color": color},
                    )
                except Exception as exc:  # noqa: BLE001
                    return _scene_error(exc, target)

            m_mode = _RE_SCENE_MODE.search(text)
            if m_mode:
                raw = m_mode.group(1).lower().replace(" ", "")
                mode = "lab" if raw == "lab" else ("ar_cam" if "cam" in raw else "ar_screen")
                self._scene.set_mode(mode)
                return AssistantReply(f"Mode 3D : {mode}.", source="local", action="scene_mode", data={"mode": mode})

        # Vision active : décrire l'environnement
        if _RE_VOIR.search(text):
            if self._vision_active is not None:
                desc = self._vision_active.get_last_description()
                if desc:
                    return AssistantReply(desc, source="local", action="vision_description")
                return AssistantReply(
                    "Je regarde autour de moi, mais je n'ai pas encore d'image à décrire. "
                    "Active la vision active dans les réglages et attends quelques secondes.",
                    source="local",
                    action="vision_no_description",
                )
            return AssistantReply(
                "La vision active n'est pas disponible pour l'instant.",
                source="local",
                action="vision_unavailable",
            )
        return None

    async def _look_at_user(self) -> AssistantReply:
        if self._gaze is None:
            return AssistantReply("Le pilotage du regard n'est pas disponible.", source="local", action="gaze_unavailable")
        import asyncio as _asyncio

        try:
            result = await _asyncio.to_thread(self._gaze.look_at_user)
        except Exception as exc:  # noqa: BLE001
            self.log.warning("Regarde-moi impossible : %s", exc)
            return AssistantReply("Je n'ai pas réussi à bouger la caméra.", source="local", action="gaze_error")
        if not isinstance(result, dict):
            result = {"ok": bool(result)}
        self.bus.publish({"type": "gaze_result", **result})
        if result.get("found"):
            if result.get("centered"):
                text = "Me voilà, je te regarde et tu es bien centré."
                action = "look_at_user"
            else:
                text = "Je te vois et j'ai orienté la caméra vers toi, sans confirmer un centrage parfait."
                action = "look_at_user_partial"
            return AssistantReply(text, source="local", action=action, data={"gaze": result})
        reason = str(result.get("reason") or "visage_non_detecte")
        if reason == "camera_indisponible":
            text = "La caméra n'est pas disponible pour l'instant."
        elif "arret_urgence" in reason or "emergency" in reason:
            text = "L'arrêt d'urgence est actif : je ne bouge pas la caméra tant que tu n'as pas repris l'agent."
        else:
            text = "Je ne trouve pas ton visage, même après une courte recherche. Vérifie que tu es devant la caméra."
        return AssistantReply(text, source="local", action="look_at_user_not_found", data={"gaze": result})

    async def _try_notes_ai(self, text: str) -> AssistantReply | None:
        low = text.lower()
        if not (("note" in low) or ("tâche" in low) or ("tache" in low) or ("liste" in low)):
            return None
        if _RE_NOTE_TASK_NOTE.search(text):
            notes = self.store.list_notes(100, extended=True)
            from .notes_ai import extract_tasks

            tasks = extract_tasks(notes)
            if not tasks:
                return AssistantReply(
                    "Je ne trouve aucune tâche dans tes notes pour l'instant.",
                    source="local",
                    action="notes_tasks",
                    data={"tasks": []},
                )
            content = "Tâches :\n" + "\n".join(f"- {t['task']}" for t in tasks[:20])
            note_id = self.store.add_note(content, folder="Tâches", tags="taches")
            self.bus.publish({"type": "notes_updated"})
            return AssistantReply(
                f"J'ai créé une note de {min(len(tasks), 20)} tâche(s) dans le dossier Tâches.",
                source="local",
                action="notes_tasks_note",
                data={"note_id": note_id, "tasks": tasks},
            )
        if _RE_NOTE_TASKS.search(text):
            notes = self.store.list_notes(100, extended=True)
            from .notes_ai import extract_tasks

            tasks = extract_tasks(notes)
            if not tasks:
                return AssistantReply("Aucune tâche détectée dans tes notes.", source="local", action="notes_tasks", data={"tasks": []})
            listing = " ; ".join(t["task"] for t in tasks[:5])
            return AssistantReply(
                f"{len(tasks)} tâche(s) trouvée(s) dans tes notes : {listing}.",
                source="local",
                action="notes_tasks",
                data={"tasks": tasks},
            )
        if _RE_NOTE_ORGANIZE.search(text):
            from .notes_ai import organize_notes

            result = organize_notes(self.store, apply=True)
            self.bus.publish({"type": "notes_updated"})
            if not result["moves"]:
                return AssistantReply("Tes notes sont déjà bien rangées.", source="local", action="notes_organized", data=result)
            details = ", ".join(f"{m['to']}" for m in result["moves"][:5])
            return AssistantReply(
                f"J'ai rangé {len(result['moves'])} note(s) par thème ({details}).",
                source="local",
                action="notes_organized",
                data=result,
            )
        action = None
        if _RE_NOTE_REPHRASE.search(text):
            action = "rephrase"
        elif _RE_NOTE_CORRECT.search(text):
            action = "correct"
        elif _RE_NOTE_AI.search(text):
            action = "summarize"
        if action is None:
            return None
        notes = self.store.list_notes(100, extended=True)
        if action in ("rephrase", "correct"):
            notes = self.store.list_notes(1, extended=True)
        from .notes_ai import ai_note_action

        result = await ai_note_action(action, notes, self.llm_chat, logger=self.log)
        if not result.get("ok"):
            fallback = result.get("fallback_text")
            msg = fallback or str(result.get("text") or "Action impossible sur les notes.")
            return AssistantReply(msg, source="local", action=f"notes_{action}_error", data={"error": result.get("error")})
        out_text = str(result.get("text") or "").strip()
        if action in ("rephrase", "correct") and out_text and notes:
            # Propose la reformulation/correction dans la note (sans écraser sans accord ?)
            # On la renvoie à l'oral et on la stocke comme note brouillon pour l'utilisateur.
            self.store.add_note(out_text, folder="Révisions", tags=action)
            self.bus.publish({"type": "notes_updated"})
            out_text += " (enregistré dans le dossier Révisions)"
        return AssistantReply(
            out_text,
            source="llm",
            action=f"notes_{action}",
            provider=result.get("provider"),
            model=result.get("model"),
            data=result,
        )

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

    def _agent_history(self) -> list[dict[str, str]]:
        return [
            {"role": m["role"], "content": m["content"]}
            for m in self.store.recent_messages(CONTEXT_EXCHANGES * 2)
            if m.get("role") in ("user", "assistant") and m.get("content")
        ]

    async def _ask_agent(self, text: str) -> AssistantReply:
        import time as _time

        t0 = _time.perf_counter()
        try:
            result = await self.agent.run(text, history=self._agent_history(), mode="chat")
        except Exception as exc:  # noqa: BLE001
            self.log.error("Agent LLM indisponible : %s", exc)
            return AssistantReply(
                "Désolé, je n'arrive pas à joindre mon cerveau pour l'instant.",
                source="llm",
                action="llm_error",
            )
        latency = float(getattr(result, "latency_ms", 0.0) or 0.0)
        if latency <= 0.0:
            latency = (_time.perf_counter() - t0) * 1000.0
        tool_calls = list(getattr(result, "tool_calls", []) or [])
        data = {
            "steps": int(getattr(result, "steps", 0) or 0),
            "tool_calls": tool_calls,
            "interrupted": bool(getattr(result, "interrupted", False)),
        }
        return AssistantReply(
            str(getattr(result, "text", "") or "").strip() or "Je n'ai rien à dire, bizarre.",
            source="llm",
            action="agent" if tool_calls else None,
            provider=getattr(result, "provider", None),
            model=getattr(result, "model", None),
            latency_ms=latency,
            data=data,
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
        self._notify_activity()
        return reply
