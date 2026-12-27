"""Tests de non-régression Phase 1 (B1 à B6)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

import stanley.config as config
from stanley.agent.tools import AgentContext, build_tool_registry
from stanley.audio.audio_utils import resample
from stanley.audio.stt import (
    PROJECT_VOCABULARY,
    STTResult,
    WhisperSTT,
    recommended_stt_model,
    resolve_stt_model,
    stt_model_available,
    stt_model_choices,
)
from stanley.audio.voice_service import VoiceService, adaptive_vad_threshold
from stanley.brain.assistant import Assistant
from stanley.bus import EventBus
from stanley.config import AgentSettings, AudioSettings, Settings
from stanley.controller import MenuController
from stanley.memory.store import MemoryStore
from stanley.memory.visual import VisualMemory
from stanley.scene3d.store import Scene3DError, SceneStore
from stanley.vision.camera_manager import CameraManager
from stanley.vision.camera_ptz import UvcCameraController
from stanley.vision.scene import SceneAnalysis


def run(coro):
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# B4 — remarques spontanées désactivées par défaut et migrées
# ---------------------------------------------------------------------------
def test_b4_spontaneous_default_and_prefs_migration(tmp_path, monkeypatch):
    assert AgentSettings().spontaneous_enabled is False
    prefs = tmp_path / "prefs.json"
    prefs.write_text(
        json.dumps(
            {
                "vision": {"camera_index": 0},
                "audio": {"input_device": 1, "silence_ms": 900, "max_record_s": 12.0},
                "agent": {"spontaneous_enabled": True},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "PREFS_PATH", prefs)
    monkeypatch.setattr(config, "_cache", None)
    loaded = config.load_settings()
    assert loaded.vision.camera_index == 0
    assert loaded.agent.spontaneous_enabled is False
    assert loaded.audio.input_device == 1
    assert loaded.audio.silence_ms == 2500
    assert loaded.audio.max_record_s == 60.0
    written = json.loads(prefs.read_text(encoding="utf-8"))
    assert written["agent"]["spontaneous_enabled"] is False
    assert written["vision"]["camera_index"] == 0
    assert written["audio"]["silence_ms"] == 2500
    assert written["audio"]["max_record_s"] == 60.0
    assert written["prefs_version"] == 2


def test_prefs_v2_keeps_custom_audio_values(tmp_path, monkeypatch):
    prefs = tmp_path / "prefs.json"
    prefs.write_text(
        json.dumps(
            {
                "prefs_version": 2,
                "audio": {"silence_ms": 900, "max_record_s": 12.0},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(config, "PREFS_PATH", prefs)
    monkeypatch.setattr(config, "_cache", None)
    loaded = config.load_settings()
    assert loaded.audio.silence_ms == 900
    assert loaded.audio.max_record_s == 12.0


def test_voice_level_published_around_tts():
    settings = Settings(audio=AudioSettings(voice_answers=True))
    svc, bus, _ = _voice(settings)

    class _FakeTTS:
        available = True

        def speak(self, text, should_stop=None, on_level=None):
            if on_level is not None:
                on_level(0.2)
                on_level(0.8)
            return 0.1

    svc.tts = _FakeTTS()
    run(svc.speak_reply("Bonjour. Ça va ?"))
    levels = [e for e in bus.events if e.get("type") == "voice_level"]
    assert levels, "voice_level doit être publié pendant la parole"
    assert levels[-1]["level"] == 0.0
    assert all(0.0 <= e["level"] <= 1.0 for e in levels)
    sentences = [e["text"] for e in bus.events if e.get("type") == "assistant_speech_sentence"]
    assert sentences == ["Bonjour.", "Ça va ?"]


# ---------------------------------------------------------------------------
# B1 — silence ~1,2 s réglable, durée max 60 s, VAD calibré
# ---------------------------------------------------------------------------
def test_b1_audio_defaults_and_bounds():
    a = AudioSettings()
    assert a.silence_ms == 2500
    assert a.max_record_s == 60.0
    with pytest.raises(ValidationError):
        AudioSettings(silence_ms=100)
    with pytest.raises(ValidationError):
        AudioSettings(silence_ms=6000)
    with pytest.raises(ValidationError):
        AudioSettings(max_record_s=61)
    with pytest.raises(ValidationError):
        AudioSettings(vad_threshold=0)


def test_b1_adaptive_vad_threshold():
    assert adaptive_vad_threshold(0.006, 0.0) == pytest.approx(0.006)
    assert adaptive_vad_threshold(0.006, 0.02) > 0.02
    assert adaptive_vad_threshold(0.006, 1.0) <= 0.25


class _Bus:
    def __init__(self):
        self.events: list[dict] = []

    def publish(self, event: dict) -> None:
        self.events.append(dict(event))


class _AssistantStub:
    def __init__(self):
        self.texts: list[str] = []

    async def handle_text(self, text: str, *, source: str = "text"):
        self.texts.append(text)
        return SimpleNamespace(text="ok")


def _voice(settings: Settings, assistant=None):
    bus = _Bus()
    store = SimpleNamespace()
    assistant = assistant or _AssistantStub()
    svc = VoiceService(lambda: settings, bus, store, assistant, logger=logging.getLogger("test"))
    return svc, bus, assistant


def test_b1_voice_calibration_and_silence_end():
    settings = Settings(audio=AudioSettings(silence_ms=1200, max_record_s=60.0, vad_threshold=0.006))
    svc, bus, _ = _voice(settings)
    with svc._lock:
        svc.state = "listening"
        svc._wake_mode = True
        svc._capture = []
        svc._capture_started = time.perf_counter()
        svc._speech_seen = False
        svc._last_voice = 0.0
    # Bruit ambiant constant : le seuil s'adapte et le bruit seul ne déclenche rien.
    noise = np.full(4800, 0.012, dtype=np.float32)
    for _ in range(12):
        svc._on_audio(noise.reshape(-1, 1), 4800, None, None)
    assert svc._speech_seen is False
    assert svc._noise_floor > 0.0
    assert svc._calibrated_threshold > settings.audio.vad_threshold
    # Parole clairement au-dessus du seuil.
    svc._on_audio(np.full((4800, 1), 0.08, dtype=np.float32), 4800, None, None)
    assert svc._speech_seen is True
    assert svc.state == "listening"
    # Silence de 1,2 s : fin de phrase.
    svc._last_voice = time.perf_counter() - 1.3
    svc._on_audio(np.zeros((4800, 1), dtype=np.float32), 4800, None, None)
    assert svc.state == "transcribing"
    assert any(e.get("type") == "voice_state" and e.get("reason") == "silence" for e in bus.events)
    status = svc.get_status()
    assert status["silence_ms"] == 1200
    assert status["max_record_s"] == 60.0


def test_voice_waits_long_pause_before_ending_capture():
    settings = Settings(audio=AudioSettings(silence_ms=2500, max_record_s=60.0))
    svc, bus, _ = _voice(settings)
    with svc._lock:
        svc.state = "listening"
        svc._wake_mode = True
        svc._capture = []
        svc._capture_started = time.perf_counter()
        svc._speech_seen = True
        svc._last_voice = time.perf_counter() - 1.0
    svc._on_audio(np.zeros((4800, 1), dtype=np.float32), 4800, None, None)
    assert svc.state == "listening"
    with svc._lock:
        svc._last_voice = time.perf_counter() - 2.6
    svc._on_audio(np.zeros((4800, 1), dtype=np.float32), 4800, None, None)
    assert svc.state == "transcribing"
    assert any(e.get("reason") == "silence" for e in bus.events if e.get("type") == "voice_state")


def test_voice_pre_roll_keeps_beginning_and_wake_heard_during_followup():
    settings = Settings(audio=AudioSettings(silence_ms=2500, max_record_s=60.0))
    svc, bus, _ = _voice(settings)

    class _FakeWake:
        enabled = True
        method = "vosk"

        def __init__(self):
            self.calls = 0
            self.detections = 0

        def feed(self, samples):
            self.calls += 1
            if self.calls == 2:
                self.detections += 1
                return True
            return False

        def reset(self):
            pass

    fake_wake = _FakeWake()
    svc.wake = fake_wake
    svc.state = "idle"
    svc._play_ack = lambda: None
    block = np.full((4800, 1), 0.08, dtype=np.float32)
    svc._on_audio(block, 4800, None, None)
    assert svc.state == "idle"
    svc._on_audio(block, 4800, None, None)
    assert svc.state == "listening"
    assert len(svc._capture) >= 2
    assert svc._speech_seen is True
    # Pendant la fenêtre de suivi, le wake word est toujours écouté.
    svc2, _, _ = _voice(settings)
    fake2 = _FakeWake()
    svc2.wake = fake2
    svc2.state = "idle"
    svc2._play_ack = lambda: None
    svc2._followup_until = time.perf_counter() + 8.0
    svc2._on_audio(np.zeros((4800, 1), dtype=np.float32), 4800, None, None)
    assert fake2.calls == 1


def test_voice_process_audio_uses_captured_had_speech_flag():
    settings = Settings(audio=AudioSettings(silence_ms=2500))
    svc, bus, _ = _voice(settings)

    class _SttMustNotRun:
        def transcribe(self, samples):
            raise AssertionError("Whisper ne doit pas tourner sur du silence")

    svc.stt = _SttMustNotRun()
    svc._speech_seen = True  # état mutable réinitialisé entre-temps
    run(svc._process_audio([np.ones(4800, dtype=np.float32)], 48000, had_speech=False))
    assert svc.state == "idle"
    assert not any(e.get("type") == "assistant_transcript" for e in bus.events)


def test_b1_voice_max_record_and_resampling():
    settings = Settings(audio=AudioSettings(silence_ms=1200, max_record_s=60.0))
    svc, bus, _ = _voice(settings)
    with svc._lock:
        svc.state = "listening"
        svc._wake_mode = True
        svc._capture = []
        svc._capture_started = time.perf_counter() - 61.0
        svc._speech_seen = True
        svc._last_voice = time.perf_counter()
    svc._on_audio(np.zeros((4800, 1), dtype=np.float32), 4800, None, None)
    assert svc.state == "transcribing"
    assert any(e.get("reason") == "max" for e in bus.events if e.get("type") == "voice_state")
    st = svc.get_status()
    assert st["stt_rate"] == 16000
    assert st["input_rate"] == 48000
    assert st["resampling"] is True
    raw = np.ones(4800, dtype=np.float32)
    assert resample(raw, 48000, 16000).size == 1600


def test_b2_doute_demande_confirmation(monkeypatch):
    settings = Settings(audio=AudioSettings(voice_answers=False, tts_enabled=False))
    assistant = _AssistantStub()
    svc, bus, _ = _voice(settings, assistant)
    calls = {"n": 0}

    def fake_transcribe(audio):
        calls["n"] += 1
        if calls["n"] == 1:
            return STTResult("agrandis le cone", 10.0, "small", "cpu", 1.0, confidence=0.2, uncertain=True)
        return STTResult("oui", 8.0, "small", "cpu", 1.0, confidence=0.99, uncertain=False)

    monkeypatch.setattr(svc.stt, "transcribe", fake_transcribe)
    svc._speech_seen = True
    run(svc._process_audio([np.ones(4800, dtype=np.float32) * 0.1], 48000))
    assert assistant.texts == []
    assert svc._pending_confirmation == "agrandis le cone"
    transcript = [e for e in bus.events if e.get("type") == "assistant_transcript"][-1]
    assert transcript["uncertain"] is True
    assert transcript["language"] == "fr"
    assert transcript["input_rate"] == 48000
    assert transcript["stt_rate"] == 16000
    assert transcript["resampled"] is True
    assert any(e.get("action") == "confirm_transcript" for e in bus.events)
    run(svc._process_audio([np.ones(4800, dtype=np.float32) * 0.1], 48000))
    assert assistant.texts == ["agrandis le cone"]


# ---------------------------------------------------------------------------
# B2 — Whisper : beam 5, français forcé, vocabulaire projet, modèle selon GPU
# ---------------------------------------------------------------------------
def test_b2_stt_model_choice_and_transcribe_options():
    assert recommended_stt_model(True) == "large-v3-turbo"
    assert recommended_stt_model(False) == "small"
    assert resolve_stt_model("auto", True) == "large-v3-turbo"
    assert resolve_stt_model("small", True) == "small"
    choices_gpu = stt_model_choices(True)
    assert any(c["value"] == "large-v3-turbo" and c["recommended"] for c in choices_gpu)
    choices_cpu = stt_model_choices(False)
    assert any(c["value"] == "medium" for c in choices_cpu)
    assert any(c["value"] == "small" and c["recommended"] for c in choices_cpu)

    captured = {}

    class FakeSeg:
        def __init__(self, text, logprob, no_speech):
            self.text = text
            self.avg_logprob = logprob
            self.no_speech_prob = no_speech

    class FakeModel:
        def transcribe(self, audio, **kwargs):
            captured.update(kwargs)
            return iter([FakeSeg(" bonjour ", -0.2, 0.05), FakeSeg("Stanley", -0.1, 0.02)]), SimpleNamespace(language="fr")

    stt = WhisperSTT("small", "cpu")
    stt._model = FakeModel()
    stt._active_device = "cpu"
    result = stt.transcribe(np.zeros(1600, dtype=np.float32), language="en")
    assert captured["language"] == "fr"
    assert captured["beam_size"] == 5
    assert "Stanley" in captured["initial_prompt"]
    assert "cône" in captured["initial_prompt"].lower()
    assert "Stanley" in PROJECT_VOCABULARY
    assert result.text == "bonjour Stanley"
    assert result.language == "fr"
    assert result.uncertain is False
    assert result.confidence > 0.7

    class BadModel:
        def transcribe(self, audio, **kwargs):
            return iter([FakeSeg(" doute", -2.0, 0.9)]), SimpleNamespace(language="fr")

    stt._model = BadModel()
    doubtful = stt.transcribe(np.zeros(1600, dtype=np.float32))
    assert doubtful.uncertain is True


def test_b2_aucun_telechargement_silencieux(tmp_path, monkeypatch):
    missing = tmp_path / "medium"
    assert stt_model_available("medium", missing) is False
    called = {"n": 0}

    class ShouldNotLoad:
        def __init__(self, *args, **kwargs):
            called["n"] += 1

    import faster_whisper

    monkeypatch.setattr(faster_whisper, "WhisperModel", ShouldNotLoad)
    stt = WhisperSTT("medium", "cpu", model_dir=missing)
    with pytest.raises(RuntimeError, match="indisponible localement"):
        stt.load()
    assert called["n"] == 0


# ---------------------------------------------------------------------------
# B3 — rotation objet exacte, caméra multi-pas et angle réel
# ---------------------------------------------------------------------------
def test_b3_rotation_exacte_tout_angle_axe_vertical_par_defaut():
    store = SceneStore()
    obj = store.create_primitive("box", name="cube", rotation=[0, 0, 0])["object"]
    for expected in (90, 180, 360, -270):
        store.set_object_rotation(id=obj["id"], rotation=[0, 0, 0])
        r = store.rotate_object(id=obj["id"], degrees=expected)
        assert r["objects"][0]["rotation"][1] == pytest.approx(float(expected))
    store.rotate_object(id=obj["id"], axis="x", degrees=180)
    assert store.get_object_properties(id=obj["id"])["object"]["rotation"][0] == pytest.approx(180.0)
    # 180 + 180 relatif = 360 exact (pas de repli silencieux).
    store.set_object_rotation(id=obj["id"], rotation=[0, 0, 0])
    store.rotate_object(id=obj["id"], degrees=180)
    r = store.rotate_object(id=obj["id"], degrees=180)
    assert r["objects"][0]["rotation"][1] == pytest.approx(360.0)


def test_b3_camera_multi_pas_limites_et_urgence(tmp_path):
    cam = CameraManager(UvcCameraController(), clock=lambda: 0.0)
    cfg = Settings(agent=AgentSettings())
    ctx = AgentContext(
        frame_provider=lambda: np.zeros((48, 64, 3), dtype=np.uint8),
        scene_analyzer=SimpleNamespace(analyze_frame=lambda *a, **k: SceneAnalysis("test", [])),
        memory=VisualMemory(tmp_path / "v.db"),
        camera=cam,
        settings_provider=lambda: cfg,
        sleep=lambda s: None,
        motion_settle_s=0.0,
    )
    reg = build_tool_registry(ctx)
    moved = reg.execute("move_camera", {"direction": "left", "amount": 180})
    assert moved["ok"] is True
    assert cam.position.pan == pytest.approx(90.0)
    assert moved["applied_degrees"]["pan"] == pytest.approx(90.0)
    assert moved["requested_degrees"] == pytest.approx(180.0)
    assert moved["reached_position"]["pan"] == pytest.approx(90.0)
    assert moved["limit_reached"] is True
    assert "90" in moved["message"]
    # Retour vers l'autre butée : l'angle réel annoncé est -180°.
    back = reg.execute("move_camera", {"direction": "right", "amount": 500})
    assert cam.position.pan == pytest.approx(-90.0)
    assert back["applied_degrees"]["pan"] == pytest.approx(-180.0)
    assert back["limit_reached"] is True
    cam.emergency_stop()
    blocked = reg.execute("move_camera", {"direction": "left", "amount": 10})
    assert blocked["ok"] is False
    assert blocked["reason"] == "arret_urgence"
    assert cam.position.pan == pytest.approx(-90.0)


# ---------------------------------------------------------------------------
# B5/B6 — recherche robuste, commandes vocales, suppression et annulation
# ---------------------------------------------------------------------------
def _assistant_with_scene(tmp_path):
    bus = EventBus()
    store = MemoryStore(tmp_path / "mem.db")
    menu = MenuController(bus)
    scene = SceneStore()
    assistant = Assistant(store, bus, menu, logger=logging.getLogger("test"), scene=scene)
    return assistant, scene


def test_b5_recherche_par_type_couleur_synonyme_selection_dernier():
    store = SceneStore()
    assert store.create_primitive("cone", color="rouge")["ok"]
    assert store.create_primitive("sphere", color="bleu", name="balle")["ok"]
    assert store.get_object_properties(name="le cône")["object"]["kind"] == "cone"
    assert store.get_object_properties(name="cône rouge")["object"]["kind"] == "cone"
    assert store.get_object_properties(name="boule")["object"]["kind"] == "sphere"
    assert store.get_object_properties(name="le dernier")["object"]["kind"] == "sphere"
    store.select_object(name="cône")
    assert store.get_object_properties(name="la sélection")["object"]["kind"] == "cone"
    assert store.rotate_object(name="cône rouge", degrees=90)["ok"]


def test_b5_ambiguite_demande_clarification(tmp_path):
    store = SceneStore()
    store.create_primitive("cone", color="rouge", name="cone_a")
    store.create_primitive("cone", color="bleu", name="cone_b")
    with pytest.raises(Scene3DError) as exc:
        store.get_object_properties(name="le cône")
    assert "objet_ambigu" in str(exc.value)
    assistant, scene = _assistant_with_scene(tmp_path)
    scene.create_primitive("cone", name="cone_a")
    scene.create_primitive("cone", name="cone_b")
    reply = run(assistant.handle_text("agrandis le cône"))
    assert reply.action == "scene_object_ambiguous"
    assert "plusieurs" in reply.text.lower() or "précis" in reply.text.lower() or "ambigu" in reply.text.lower()


def test_b5_agrandis_le_cone(tmp_path):
    assistant, scene = _assistant_with_scene(tmp_path)
    created = scene.create_primitive("cone", color="rouge", name="cône")["object"]
    reply = run(assistant.handle_text("agrandis le cône"))
    assert reply.action == "scene_object_scaled"
    obj = scene.get_object_properties(id=created["id"])["object"]
    assert obj["scale"][0] > 1.0


def test_b6_suppression_vocale_vider_confirmer_et_annuler(tmp_path):
    assistant, scene = _assistant_with_scene(tmp_path)
    cone = scene.create_primitive("cone", name="cône")["object"]
    box = scene.create_primitive("box", name="boîte")["object"]
    reply = run(assistant.handle_text("supprime le cône"))
    assert reply.action == "scene_object_deleted"
    ids = [o["id"] for o in scene.get_scene_objects()["objects"]]
    assert cone["id"] not in ids and box["id"] in ids
    # « annule » restaure l'objet supprimé.
    undo = run(assistant.handle_text("annule"))
    assert undo.action == "scene_undo"
    assert {o["id"] for o in scene.get_scene_objects()["objects"]} == {cone["id"], box["id"]}
    # « vide la scène » exige une confirmation explicite.
    confirm = run(assistant.handle_text("vide la scène"))
    assert confirm.action == "confirm_clear_scene"
    assert len(scene.get_scene_objects()["objects"]) == 2
    assert run(assistant.handle_text("non")).action == "cancelled"
    assert len(scene.get_scene_objects()["objects"]) == 2
    assert run(assistant.handle_text("vide la scène")).action == "confirm_clear_scene"
    cleared = run(assistant.handle_text("oui"))
    assert cleared.action == "scene_cleared"
    assert scene.get_scene_objects()["objects"] == []
    assert run(assistant.handle_text("annule")).action == "scene_undo"
    assert len(scene.get_scene_objects()["objects"]) == 2


def test_suppression_conversationnelle_passe_au_llm(tmp_path):
    bus = EventBus()
    store = MemoryStore(tmp_path / "conv.db")
    scene = SceneStore()
    scene.create_primitive("cone", name="sapin")

    class SpyAgent:
        def __init__(self):
            self.calls = []

        async def run(self, text, **kwargs):
            self.calls.append(text)
            from stanley.agent.loop import AgentResult

            return AgentResult(text="J'ai supprimé le sapin.", provider="fake", model="m", steps=1)

    agent = SpyAgent()
    assistant = Assistant(store, bus, MenuController(bus), logger=logging.getLogger("test"), scene=scene, agent=agent)
    reply = run(assistant.handle_text("supprime moi ce sapin c'est pas une montagne ça"))
    assert agent.calls == ["supprime moi ce sapin c'est pas une montagne ça"]
    assert reply.text == "J'ai supprimé le sapin."

    # Nom court mais introuvable -> passe aussi à l'agent quand l'agent est présent
    reply2 = run(assistant.handle_text("supprime la montagne"))
    assert agent.calls[-1] == "supprime la montagne"
    assert reply2.text == "J'ai supprimé le sapin."
