"""Tests des nouvelles intentions de l'assistant (regarde-moi, scène, notes IA)."""

from __future__ import annotations

import asyncio
import logging

import pytest

from stanley.brain.assistant import Assistant, LLMReply
from stanley.brain.notes_ai import ai_note_action
from stanley.bus import EventBus
from stanley.controller import MenuController
from stanley.memory.store import MemoryStore


def run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def env_parts(tmp_path):
    bus = EventBus()
    store = MemoryStore(tmp_path / "mem.db")
    menu = MenuController(bus)
    return bus, store, menu


def make_assistant(env_parts, gaze=None, scene=None, scene_library=None):
    bus, store, menu = env_parts

    class FakeLLM:
        async def __call__(self, messages, **kwargs):
            return LLMReply(text="réponse faux LLM", provider="fake", model="fake-1", latency_ms=1.0)

    return Assistant(
        store, bus, menu,
        logger=logging.getLogger("test"),
        llm_chat=FakeLLM(),
        gaze=gaze, scene=scene, scene_library=scene_library,
    )


class FakeGaze:
    def __init__(self, result):
        self.result = result
        self.called_with = None

    def look_at_user(self, identity=None):
        self.called_with = identity
        return self.result


class FakeScene:
    def __init__(self):
        self.mode = "lab"
        self.undos = 0
        self.redos = 0
        self.deleted = False

    def state(self):
        return {"mode": self.mode, "selected_id": 1, "objects": []}

    def undo(self):
        self.undos += 1
        return {"last_operation": "create"}

    def redo(self):
        self.redos += 1
        return {}

    def reset(self, scene_name="scene"):
        self.mode = "lab"
        return {"scene": scene_name, "objects": 0}

    def set_mode(self, mode):
        self.mode = mode
        return {"mode": mode}

    def delete_object(self):
        self.deleted = True
        return {"ok": True}


class FakeSceneLibrary:
    def __init__(self):
        self.saved = None
        self.loaded = None

    def save_scene(self, name=None):
        self.saved = name or "scene_auto"
        return {"ok": True, "scene": self.saved, "objects": 2}

    def load_scene(self, name):
        self.loaded = name
        return {"ok": True, "scene": name, "objects": 2}

    def list_scenes(self):
        return [{"name": "s1"}, {"name": "s2"}]


def test_regarde_me_trouve(env_parts):
    gaze = FakeGaze({"ok": True, "found": True, "centered": True})
    assistant = make_assistant(env_parts, gaze=gaze)
    reply = run(assistant.handle_text("regarde-moi"))
    assert reply.action == "look_at_user"
    assert gaze.called_with is None


def test_regarde_me_retrouve(env_parts):
    gaze = FakeGaze({"ok": True, "found": True, "centered": True})
    assistant = make_assistant(env_parts, gaze=gaze)
    reply = run(assistant.handle_text("retrouve-moi"))
    assert reply.action == "look_at_user"


def test_regarde_me_non_trouve(env_parts):
    gaze = FakeGaze({"ok": False, "found": False, "reason": "visage_non_detecte"})
    assistant = make_assistant(env_parts, gaze=gaze)
    reply = run(assistant.handle_text("cadre mon visage"))
    assert reply.action == "look_at_user_not_found"


def test_scene_undo_redo(env_parts):
    scene = FakeScene()
    assistant = make_assistant(env_parts, scene=scene)
    r1 = run(assistant.handle_text("annule"))
    assert r1.action == "scene_undo"
    assert scene.undos == 1
    r2 = run(assistant.handle_text("rétablis"))
    assert r2.action == "scene_redo"
    assert scene.redos == 1


def test_scene_mode(env_parts):
    scene = FakeScene()
    assistant = make_assistant(env_parts, scene=scene)
    reply = run(assistant.handle_text("passe en mode ar cam"))
    assert reply.action == "scene_mode"
    assert scene.mode == "ar_cam"


def test_scene_save_load(env_parts):
    lib = FakeSceneLibrary()
    assistant = make_assistant(env_parts, scene_library=lib)
    reply = run(assistant.handle_text("sauvegarde la scène sous le nom projet1"))
    assert reply.action == "scene_saved"
    assert lib.saved == "projet1"
    reply = run(assistant.handle_text("charge la scène projet1"))
    assert reply.action == "scene_loaded"
    assert lib.loaded == "projet1"


def test_notes_recherche(env_parts):
    bus, store, menu = env_parts
    store.add_note("note sur le projet 3D", folder="Projet")
    store.add_note("liste de courses", folder="Courses")
    assistant = make_assistant(env_parts)
    reply = run(assistant.handle_text("retrouve ma note sur le projet 3D"))
    assert reply.action == "notes_search"
    assert "projet 3D" in reply.text


def test_notes_dossier(env_parts):
    bus, store, menu = env_parts
    store.add_note("acheter du pain", folder="Courses")
    assistant = make_assistant(env_parts)
    reply = run(assistant.handle_text("mes notes dans le dossier Courses"))
    assert reply.action == "notes_folder"
    assert "pain" in reply.text


def test_notes_taches(env_parts):
    bus, store, menu = env_parts
    store.add_note("il faut acheter du lait", folder="Courses")
    assistant = make_assistant(env_parts)
    reply = run(assistant.handle_text("quelles sont mes tâches ?"))
    assert reply.action == "notes_tasks"
    assert "lait" in reply.text


def test_ai_note_action_local():
    class FakeStore:
        def list_notes(self, *a, **k):
            return [{"id": 1, "content": "il faut appeler le plombier", "folder": "Maison"}]
    result = run(ai_note_action("tasks", FakeStore().list_notes(), None))
    assert result["ok"]
    assert result["local"] is True
    assert result["count"] == 1
