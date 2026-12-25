"""Phase 3 : observation d'écran en mémoire, exclusions, pause, session et consentement."""

from __future__ import annotations

import asyncio
import logging

import numpy as np
import pytest

from stanley.brain.assistant import Assistant
from stanley.bus import EventBus
from stanley.config import Settings
from stanley.controller import MenuController
from stanley.memory.store import MemoryStore
from stanley.screen.observer import ScreenObservationError, ScreenObserver
from stanley.security.consent import ConsentManager
from stanley.security.journal import ActionJournal


def _make(tmp_path, **screen_updates):
    cfg = Settings()
    cfg.screen.enabled = True
    for key, value in screen_updates.items():
        setattr(cfg.screen, key, value)
    consent = ConsentManager(tmp_path / "consent.json")
    journal = ActionJournal(tmp_path / "journal.db")
    calls = []

    def capture():
        calls.append(1)
        return np.zeros((480, 640, 3), dtype=np.uint8)

    observer = ScreenObserver(
        lambda: cfg, journal, consent,
        capture_func=capture,
        foreground_func=lambda: ("notepad.exe", "brouillon"),
        describe_callback=lambda frame, prompt, online: f"analyse:{prompt}:{online}",
    )
    return cfg, consent, journal, observer, calls


def test_screen_disabled_by_default_and_status_indicator(tmp_path):
    cfg = Settings()
    assert cfg.screen.enabled is False
    assert cfg.screen.allow_online is False
    _, _, _, observer, calls = _make(tmp_path)
    status = observer.status()
    assert status["enabled"] is True
    assert status["indicator_visible"] is True
    assert status["stored_to_disk"] is False
    assert calls == []
    res = observer.capture_once(prompt="test")
    assert res["ok"] and res["captured"] and res["stored_to_disk"] is False
    assert res["mode"] == "local"
    assert len(calls) == 1


def test_screen_exclusions_skip_capture_and_sensitive_apps(tmp_path):
    cfg, _, journal, observer, calls = _make(tmp_path)
    observer._foreground = lambda: ("KeePass.exe", "Mes mots de passe")
    res = observer.capture_once(prompt="lis")
    assert res["ok"] is False and res["skipped"] is True
    assert res["reason"] == "application_exclue"
    assert calls == []
    observer._foreground = lambda: ("chrome.exe", "Mode navigation privée")
    res2 = observer.capture_once()
    assert res2["skipped"] is True
    assert calls == []
    # Aucun titre ni contenu dans le journal.
    entries = journal.recent(50)
    assert all("mot de passe" not in str(e).lower() and "navigation" not in str(e).lower() for e in entries)


def test_screen_pause_indicator_and_resume(tmp_path):
    _, _, _, observer, calls = _make(tmp_path)
    paused = observer.pause()
    assert paused["paused"] is True
    with pytest.raises(ScreenObservationError) as exc:
        observer.capture_once()
    assert "capture_ecran_en_pause" in str(exc.value)
    assert calls == []
    resumed = observer.toggle_pause()
    assert resumed["paused"] is False
    assert observer.capture_once()["ok"] is True


def test_screen_session_limited_in_time_and_stopped(tmp_path):
    _, consent, _, observer, _ = _make(tmp_path)
    with pytest.raises(ScreenObservationError) as exc:
        observer.start_session()
    assert "consentement_requis:screen_session" in str(exc.value)
    state = observer.start_session(max_s=5, consent_confirmed=True)
    assert state["active"] is True and state["session_max_s"] == 5
    assert consent.is_granted("screen_session")
    observer._session_started -= 10
    with pytest.raises(ScreenObservationError) as exc2:
        observer.capture_once()
    assert "session_ecran_expiree" in str(exc2.value)
    assert observer.status()["active"] is False
    state2 = observer.start_session(max_s=10)
    assert state2["active"] is True
    stopped = observer.stop_session()
    assert stopped["active"] is False


def test_screen_status_auto_expires_session(tmp_path):
    _, _, _, observer, calls = _make(tmp_path)
    observer.start_session(max_s=5, consent_confirmed=True)
    observer._session_started -= 10
    st = observer.status()
    assert st["active"] is False
    assert st["paused"] is False
    assert st["session_remaining_s"] == 0.0
    assert calls == []
    # Une nouvelle session explicite reste possible après expiration.
    state = observer.start_session(max_s=5, consent_confirmed=True)
    assert state["active"] is True


def test_screen_online_requires_allow_online_and_explicit_consent(tmp_path):
    cfg, consent, _, observer, calls = _make(tmp_path)
    with pytest.raises(ScreenObservationError) as exc:
        observer.capture_once(online=True)
    assert "analyse_en_ligne_desactivee" in str(exc.value)
    cfg.screen.allow_online = True
    with pytest.raises(ScreenObservationError) as exc2:
        observer.capture_once(online=True)
    assert "consentement_requis:screen_online" in str(exc2.value)
    consent.grant("screen_online", "test")
    res = observer.capture_once(prompt="resume", online=True)
    assert res["mode"] == "online" and res["ok"] is True
    assert len(calls) == 1
    assert res["warning"]


def test_voice_look_at_screen_asks_confirmation_then_captures(tmp_path):
    cfg, consent, _, observer, calls = _make(tmp_path)
    bus = EventBus()
    store = MemoryStore(tmp_path / "m.db")
    assistant = Assistant(
        store, bus, MenuController(bus), logger=logging.getLogger("test"),
        screen=observer, consent=consent, settings_provider=lambda: cfg,
    )
    reply = asyncio.run(assistant.handle_text("regarde mon écran"))
    assert reply.action == "confirm_screen_capture"
    assert calls == []
    reply2 = asyncio.run(assistant.handle_text("oui"))
    assert reply2.action == "screen_capture"
    assert calls == [1]
    reply3 = asyncio.run(assistant.handle_text("surveille mon écran"))
    assert reply3.action == "confirm_screen_session"
    reply4 = asyncio.run(assistant.handle_text("oui"))
    assert reply4.action == "screen_session"
    assert observer.status()["active"] is True
    reply5 = asyncio.run(assistant.handle_text("arrête l'écran"))
    assert reply5.action == "screen_stop"
    assert observer.status()["active"] is False


def test_voice_screen_disabled_replies_without_capture(tmp_path):
    cfg = Settings()  # désactivé par défaut
    consent = ConsentManager(tmp_path / "c.json")
    observer = ScreenObserver(lambda: cfg, ActionJournal(tmp_path / "j.db"), consent)
    bus = EventBus()
    assistant = Assistant(
        MemoryStore(tmp_path / "m.db"), bus, MenuController(bus),
        logger=logging.getLogger("test"), screen=observer, consent=consent,
        settings_provider=lambda: cfg,
    )
    reply = asyncio.run(assistant.handle_text("regarde mon écran"))
    assert reply.action == "screen_disabled"
