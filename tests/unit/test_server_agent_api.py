"""Tests API agent/confidentialité et logique d'arrêt d'urgence (runtime allégé)."""

from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import stanley.server as server
from stanley.bus import EventBus
from stanley.config import Settings
from stanley.memory.visual import VisualMemory
from stanley.vision.camera_manager import CameraManager
from stanley.vision.camera_ptz import UvcCameraController
from stanley.vision.led import LedController


class _NoopService:
    def start(self): ...
    def stop(self): ...
    def restart(self): ...


class _VisionActiveStub:
    def __init__(self):
        self.calls = []
        self.enabled = False
        self.mode = "off"

    def set_mode(self, mode):
        self.calls.append(("mode", mode))
        self.mode = mode

    def set_enabled(self, value):
        self.calls.append(("enabled", bool(value)))
        self.enabled = bool(value)

    def start(self): ...
    def stop(self): ...


class _ProactiveStub:
    def __init__(self):
        self.notes = 0
        self.manual = 0
        self.resumed = 0
        self.session = []

    def note_activity(self):
        self.notes += 1

    def note_manual_move(self):
        self.manual += 1

    def resume(self):
        self.resumed += 1

    def start(self): ...
    def stop(self): ...

    def get_status(self):
        return {"running": False, "resting": False, "paused": False}

    async def run_once(self, force=False):
        return {"observed": False, "forced": bool(force), "session": list(self.session)}


class FakeRuntime:
    emergency_stop = server.AppRuntime.emergency_stop
    resume_autonomy = server.AppRuntime.resume_autonomy
    agent_status = server.AppRuntime.agent_status
    _note_activity = server.AppRuntime._note_activity

    def apply_settings(self, new_settings):
        # Jamais d'écriture disque dans les tests (data/prefs.json réel intact).
        self.settings = new_settings
        return self.settings

    def __init__(self, tmp_path):
        self.bus = EventBus()
        self._loop = None
        self.settings = Settings()
        self.logger = logging.getLogger("test.server")
        self.tool_ctx = SimpleNamespace(cancel_event=threading.Event())
        self.vision_active = _VisionActiveStub()
        self.camera_ptz = CameraManager(UvcCameraController())
        self.led = LedController(device_name="EMEET PIXY")
        self.led.set_state("normal")
        self.proactive = _ProactiveStub()
        self.visual_memory = VisualMemory(tmp_path / "vis.db")
        self.tools = SimpleNamespace(names=["capture_image", "move_camera"])
        self.vision = _NoopService()
        self.voice = _NoopService()

    def status_payload(self):
        return {"agent": self.agent_status(), "settings": self.settings.model_dump()}


def _client(monkeypatch, tmp_path):
    runtime = FakeRuntime(tmp_path)
    monkeypatch.setattr(server, "AppRuntime", lambda: runtime)
    app = server.create_app()
    return runtime, TestClient(app)


def test_api_arret_urgence_reprise_et_blocage_modes(monkeypatch, tmp_path):
    runtime, client = _client(monkeypatch, tmp_path)
    with client as c:
        # État initial : agent normal, LED non pilotable honnêtement rapportée.
        st = c.get("/api/agent/status")
        assert st.status_code == 200
        data = st.json()
        assert data["emergency"] is False
        assert data["led"]["supported"] is False
        assert "tools" in data and "capture_image" in data["tools"]

        # Mémoire visuelle : ajout via la mémoire réelle puis lecture/effacement API.
        runtime.visual_memory.remember("clavier", description="noir", location="bureau")
        mem = c.get("/api/memory/visual?query=clavier").json()
        assert mem["objects"][0]["name"] == "clavier"
        assert mem["stats"]["objects"] == 1

        # Un mode actif avant l'arrêt d'urgence.
        assert c.post("/api/camera/ptz/mode", json={"mode": "autonomous"}).status_code == 200
        assert runtime.vision_active.mode == "autonomous"

        # ARRÊT D'URGENCE : coupe vision, mode, caméra, LED erreur, marque l'événement.
        res = c.post("/api/agent/emergency-stop", json={"reason": "api_test"})
        assert res.status_code == 200
        body = res.json()
        assert body["emergency"] is True
        assert body["camera"]["emergency"] is True
        assert body["led"]["requested_state"] == "error"
        assert ("mode", "off") in runtime.vision_active.calls
        assert ("enabled", False) in runtime.vision_active.calls
        assert runtime.vision_active.enabled is False
        assert runtime.tool_ctx.cancel_event.is_set() is True
        events = [e for e in runtime.bus.recent(20) if e.get("type") == "emergency_stop"]
        assert events and events[-1]["active"] is True

        # Aucun mode ne redémarre sans reprise explicite.
        blocked = c.post("/api/camera/ptz/mode", json={"mode": "follow"})
        assert blocked.status_code == 409
        assert blocked.json()["error"] == "arret_urgence_actif"
        assert runtime.vision_active.mode == "off"

        # La mémoire visuelle reste consultable/effaçable.
        cleared = c.post("/api/memory/visual/clear", json={}).json()
        assert cleared["persistent_cleared"] >= 1
        assert c.get("/api/memory/visual").json()["objects"] == []

        # Reprise explicite : l'urgence tombe, mais les modes restent arrêtés.
        resumed = c.post("/api/agent/resume", json={"actor": "api_test"}).json()
        assert resumed["emergency"] is False
        assert runtime.tool_ctx.cancel_event.is_set() is False
        assert runtime.proactive.resumed == 1
        assert runtime.led.get_status()["requested_state"] == "normal"
        assert runtime.vision_active.mode == "off"
        assert c.post("/api/camera/ptz/mode", json={"mode": "follow"}).status_code == 200


def test_api_observation_manuelle_et_reglages_agent(monkeypatch, tmp_path):
    runtime, client = _client(monkeypatch, tmp_path)
    with client as c:
        r = c.post("/api/agent/observe")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True and body["result"]["forced"] is True

        res = c.post(
            "/api/settings",
            json={
                "agent": {
                    "enabled": True,
                    "observation_enabled": False,
                    "spontaneous_enabled": False,
                    "exploration_enabled": False,
                    "visual_memory_enabled": False,
                }
            },
        )
        assert res.status_code == 200
        agent = res.json()["settings"]["agent"]
        assert agent["observation_enabled"] is False
        assert agent["spontaneous_enabled"] is False
        assert agent["exploration_enabled"] is False
        assert agent["visual_memory_enabled"] is False
        assert runtime.settings.agent.enabled is True

        # Le mouvement manuel prévient le contrôleur proactif (observation après bail manuel).
        before = runtime.proactive.manual
        mv = c.post("/api/camera/ptz/move", json={"pan": 5, "tilt": 0})
        assert mv.status_code == 200 and mv.json()["ok"] is True
        assert runtime.proactive.manual == before + 1

        invalid = c.post("/api/settings", json={"agent": {"exploration_max_steps": "beaucoup"}})
        assert invalid.status_code == 422
