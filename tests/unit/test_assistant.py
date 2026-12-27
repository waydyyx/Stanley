"""Tests de l'orchestrateur Assistant avec un faux LLM."""

from __future__ import annotations

import asyncio
import logging

import pytest

from stanley.brain.assistant import Assistant, LLMReply
from stanley.bus import EventBus
from stanley.controller import MenuController
from stanley.memory.store import MemoryStore


class FakeLLM:
    def __init__(self, reply_text="réponse du faux LLM"):
        self.reply_text = reply_text
        self.calls: list[list[dict]] = []

    async def __call__(self, messages, **kwargs):
        self.calls.append(messages)
        return LLMReply(text=self.reply_text, provider="fake", model="fake-1", latency_ms=3.0)


@pytest.fixture()
def env_parts(tmp_path):
    bus = EventBus()
    store = MemoryStore(tmp_path / "mem.db")
    menu = MenuController(bus)
    return bus, store, menu


def run(coro):
    return asyncio.run(coro)


def make_assistant(bus, store, menu, fake=None, **kwargs):
    return Assistant(store, bus, menu, logger=logging.getLogger("test"), llm_chat=fake or FakeLLM(), **kwargs)


def test_heure_locale(env_parts):
    bus, store, menu = env_parts
    assistant = make_assistant(bus, store, menu)
    reply = run(assistant.handle_text("Stanley, quelle heure est-il ?"))
    assert reply.source == "local"
    assert "h" in reply.text


def test_date_locale(env_parts):
    bus, store, menu = env_parts
    assistant = make_assistant(bus, store, menu)
    reply = run(assistant.handle_text("On est quel jour aujourd'hui ?"))
    assert reply.source == "local"
    assert reply.action == "date"


def test_ajout_note(env_parts):
    bus, store, menu = env_parts
    assistant = make_assistant(bus, store, menu)
    reply = run(assistant.handle_text("prends une note acheter du café"))
    assert reply.source == "local"
    assert reply.action == "note_added"
    notes = store.list_notes()
    assert notes and "café" in notes[0]["content"]


def test_liste_notes(env_parts):
    bus, store, menu = env_parts
    store.add_note("première note")
    assistant = make_assistant(bus, store, menu)
    reply = run(assistant.handle_text("quelles sont mes notes ?"))
    assert "première note" in reply.text


def test_suppression_notes_exige_confirmation(env_parts):
    bus, store, menu = env_parts
    store.add_note("a")
    store.add_note("b")
    assistant = make_assistant(bus, store, menu)
    first = run(assistant.handle_text("supprime mes notes"))
    assert first.action == "confirm_delete_notes"
    assert store.stats()["notes"] == 2  # rien supprimé sans confirmation
    oui = run(assistant.handle_text("oui"))
    assert store.stats()["notes"] == 0
    assert "supprimé" in oui.text


def test_menu_par_la_voix(env_parts):
    bus, store, menu = env_parts
    assistant = make_assistant(bus, store, menu)
    assert run(assistant.handle_text("ouvre le menu")).action == "menu_open"
    assert menu.menu_open
    assert run(assistant.handle_text("ferme le menu")).action == "menu_close"
    assert not menu.menu_open


def test_suivi_camera_activable_et_desactivable_par_la_voix(env_parts):
    bus, store, menu = env_parts

    class FakeVision:
        def __init__(self):
            self.modes = []

        def set_mode(self, mode):
            self.modes.append(mode)

    class FakeCamera:
        is_emergency = False

    vision = FakeVision()
    assistant = make_assistant(bus, store, menu, vision_active=vision, camera=FakeCamera())
    enabled = run(assistant.handle_text("Stanley, active le mode suivi IA"))
    disabled = run(assistant.handle_text("Stanley, désactive le suivi IA"))

    assert enabled.action == "camera_follow_started"
    assert disabled.action == "camera_follow_stopped"
    assert vision.modes == ["follow", "off"]


def test_suivi_camera_respecte_arret_urgence(env_parts):
    bus, store, menu = env_parts

    class FakeVision:
        modes = []

        def set_mode(self, mode):
            self.modes.append(mode)

    class EmergencyCamera:
        is_emergency = True

    vision = FakeVision()
    assistant = make_assistant(bus, store, menu, vision_active=vision, camera=EmergencyCamera())
    reply = run(assistant.handle_text("active le mode suivi IA"))

    assert reply.action == "camera_follow_blocked"
    assert vision.modes == []


def test_llm_utilise_et_memorise(env_parts):
    bus, store, menu = env_parts
    fake = FakeLLM("Voilà ta réponse.")
    assistant = make_assistant(bus, store, menu, fake)
    reply = run(assistant.handle_text("parle-moi de l'espace"))
    assert reply.source == "llm"
    assert reply.text == "Voilà ta réponse."
    # contexte système + 1 user envoyés
    assert fake.calls[0][0]["role"] == "system"
    assert fake.calls[0][-1] == {"role": "user", "content": "parle-moi de l'espace"}
    # échange mémorisé
    msgs = store.recent_messages(10)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["provider"] == "fake"


def test_contexte_5_derniers_echanges(env_parts):
    bus, store, menu = env_parts
    for i in range(8):
        store.add_message("user", f"q{i}")
        store.add_message("assistant", f"r{i}")
    fake = FakeLLM()
    assistant = make_assistant(bus, store, menu, fake)
    run(assistant.handle_text("nouvelle question"))
    messages = fake.calls[0]
    # system + 10 messages d'historique + 1 nouvelle question
    assert len(messages) == 12
    assert messages[1]["content"] == "q3"  # les plus anciens sont tombés


def test_evenements_publiés(env_parts):
    bus, store, menu = env_parts
    assistant = make_assistant(bus, store, menu)
    run(assistant.handle_text("quelle heure"))
    events = [e for e in bus.recent(20) if e.get("type") == "assistant_reply"]
    assert events and events[-1]["action"] == "time"


def test_texte_vide(env_parts):
    bus, store, menu = env_parts
    assistant = make_assistant(bus, store, menu)
    reply = run(assistant.handle_text("   "))
    assert reply.source == "local"
