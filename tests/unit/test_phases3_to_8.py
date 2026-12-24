"""Tests unitaires phases 3 à 8 (mocks réseau, pas de données sensibles)."""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from stanley.bridges.blender import BlenderBridgeClient, BlenderBridgeError, generate_token
from stanley.memory.long_term import LongTermMemory, LongMemoryError, looks_sensitive
from stanley.pc.control import PCControlError, PCControlService
from stanley.screen.observer import ScreenObservationError, ScreenObserver
from stanley.security.consent import ConsentManager
from stanley.security.credentials import CredentialVault, MemoryCredentialBackend
from stanley.security.journal import ActionJournal
from stanley.services.briefing import BriefingService
from stanley.services.email_service import EmailError, EmailService
from stanley.services.files_service import FilesError, FilesService
from stanley.services.organizer import Organizer
from stanley.services.web_search import WebSearchError, WebSearchService
from stanley.services.weather import WeatherService
from stanley.audio.voice_id import VoiceIDError, VoiceIdentityService


# --------------------------------------------------------------------------- phase 5 : mémoire longue
def test_long_memory_remember_list_forget(tmp_path):
    m = LongTermMemory(tmp_path / "lm.db")
    item = m.remember("J'aime le thé vert", category="preference", tags=["boisson"])
    assert item["content"] == "J'aime le thé vert"
    assert m.count() == 1
    listed = m.list_memories()
    assert len(listed) == 1
    found = m.search("thé")
    assert len(found) == 1
    updated = m.update(item["id"], "J'aime le café noir")
    assert updated["content"] == "J'aime le café noir"
    removed = m.forget(memory_id=item["id"])
    assert removed == 1
    assert m.count() == 0


def test_long_memory_refuse_sensible(tmp_path):
    m = LongTermMemory(tmp_path / "lm.db")
    with pytest.raises(LongMemoryError) as exc:
        m.remember("mon mot de passe est azerty")
    assert "donnee_sensible_refusee" in str(exc.value)
    assert m.count() == 0


def test_long_memory_limite(tmp_path):
    m = LongTermMemory(tmp_path / "lm.db", max_items=10)
    for i in range(10):
        m.remember(f"item {i}")
    assert m.count() == 10
    with pytest.raises(LongMemoryError) as exc:
        m.remember("item 11")
    assert "limite_memoire_atteinte" in str(exc.value)


def test_looks_sensitive():
    assert looks_sensitive("mon iban est FR12")
    assert looks_sensitive("code cvv 123")
    assert not looks_sensitive("j'aime la pluie")


# --------------------------------------------------------------------------- phase 5 : organisateur
def test_organizer_event_reminder_timer(tmp_path):
    o = Organizer(tmp_path / "org.db")
    ev = o.add_event("Réunion", "2026-01-15T09:00:00", recurrence="none")
    assert ev["title"] == "Réunion"
    rem = o.add_reminder("Appeler", (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat())
    assert rem["done"] == 0
    due = o.due_reminders()
    assert len(due) == 1
    ack = o.ack_reminder(rem["id"])
    assert ack["done"] == 1
    tm = o.add_timer(10, "test")
    due_t = o.due_timers(now=(datetime.now(timezone.utc) + timedelta(seconds=20)).isoformat())
    assert len(due_t) == 1
    assert o.ack_timer(tm["id"]) is True


def test_organizer_recurrence_monthly(tmp_path):
    o = Organizer(tmp_path / "org.db")
    o.add_event("Loyer", "2026-01-05T08:00:00", recurrence="monthly")
    start = "2026-01-01T00:00:00"
    end = "2026-03-01T00:00:00"
    events = o.list_events(start=start, end=end)
    assert len(events) >= 2  # jan + fev


# --------------------------------------------------------------------------- phase 5/6 : météo et briefing (mocks)
class _FakeResp:
    def __init__(self, data):
        self._data = data
    def raise_for_status(self):
        pass
    def json(self):
        return self._data


def test_weather_summary_mocked(tmp_path):
    geo = {"results": [{"name": "Paris", "country": "France", "latitude": 48.8, "longitude": 2.3}]}
    forecast = {
        "current": {"temperature_2m": 12.5, "weather_code": 2, "apparent_temperature": 11.0, "wind_speed_10m": 10.0},
        "daily": {"time": ["2026-01-15"], "temperature_2m_max": [14.0], "temperature_2m_min": [6.0], "precipitation_probability_max": [30]},
    }
    with mock.patch.object(WeatherService, "_get", side_effect=[geo, forecast]):
        w = WeatherService(timeout_s=2.0)
        text = w.summary_text("Paris")
        assert "Paris" in text and "12" in text and "partiellement nuageux" in text
        f = w.forecast("Paris")
        assert f["resolved_name"] == "Paris"


def test_briefing_build(tmp_path):
    o = Organizer(tmp_path / "org.db")
    o.add_event("Réunion", (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat())
    w = WeatherService(timeout_s=2.0)
    settings = SimpleNamespace(
        email=SimpleNamespace(enabled=False),
        agenda=SimpleNamespace(enabled=True, morning_briefing_enabled=True, morning_time="07:30",
                               weather_locations=["Paris"], briefing_weather=True, briefing_agenda=True,
                               briefing_tasks=True, briefing_emails=True),
        weather=SimpleNamespace(enabled=True),
    )
    store = SimpleNamespace()
    b = BriefingService(lambda: settings, o, w, notes_store=store, email_service=None)
    data = b.build()
    assert "text" in data
    assert "sections" in data


# --------------------------------------------------------------------------- phase 6 : email (mock)
def test_email_create_draft_confirmed_and_blocked_send(tmp_path):
    vault = CredentialVault()
    journal = ActionJournal(tmp_path / "j.db")
    oauth = SimpleNamespace(token=lambda: None)
    email = EmailService(lambda: SimpleNamespace(email=SimpleNamespace(enabled=True, drafts_only=True, max_results=10, account="", oauth_client_id="", client_secret_ref="stanley_google_client_secret", token_ref="stanley_google_oauth")), vault, journal, oauth=oauth)
    st = email.status()
    assert st["drafts_only"] is True
    assert st["send_allowed"] is False
    with pytest.raises(EmailError):
        email.send_message(to="a@b.c", subject="s", body="b")


def test_email_status_unconfigured(tmp_path):
    vault = CredentialVault()
    journal = ActionJournal(tmp_path / "j.db")
    oauth = SimpleNamespace(token=lambda: None)
    email = EmailService(lambda: SimpleNamespace(email=SimpleNamespace(enabled=True, drafts_only=True, max_results=10, account="", oauth_client_id="", client_secret_ref="stanley_google_client_secret", token_ref="stanley_google_oauth")), vault, journal, oauth=oauth)
    st = email.status()
    assert st["configured"] is False


# --------------------------------------------------------------------------- phase 6 : web search (mock)
def test_web_search_requires_consent(tmp_path):
    settings = lambda: SimpleNamespace(web_search=SimpleNamespace(enabled=False, provider="duckduckgo", max_results=5, timeout_s=5.0))
    consent = ConsentManager(tmp_path / "c.json")
    journal = ActionJournal(tmp_path / "j.db")
    ws = WebSearchService(settings, consent, journal)
    with pytest.raises(WebSearchError):
        ws.search("test", authorized=False)


def test_web_search_format_short(tmp_path):
    settings = lambda: SimpleNamespace(web_search=SimpleNamespace(enabled=True, provider="duckduckgo", max_results=5, timeout_s=5.0))
    consent = ConsentManager(tmp_path / "c.json")
    journal = ActionJournal(tmp_path / "j.db")
    ws = WebSearchService(settings, consent, journal)
    consent.grant("web_search", "test")
    result = {"ok": True, "results": [{"title": "t", "url": "https://example.com/page", "domain": "example.com", "snippet": "s", "published_date": None, "fetched_date": "2026-01-15"}]}
    short = ws.format_short("q", result)
    assert "example.com" in short


# --------------------------------------------------------------------------- phase 6 : fichiers
def test_files_read_only_allowed_extensions(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "note.txt").write_text("contenu texte", encoding="utf-8")
    (allowed / "secret.exe").write_bytes(b"\x00\x01")
    settings = lambda: SimpleNamespace(files=SimpleNamespace(enabled=True, allowed_folders=[str(allowed)], max_file_mb=20, max_excerpt_chars=8000))
    f = FilesService(settings)
    st = f.status()
    assert st["enabled"] is True
    data = f.read(str(allowed / "note.txt"))
    assert "contenu texte" in data.get("text", "")
    with pytest.raises(FilesError):
        f.read(str(allowed / "secret.exe"))


def test_files_search(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "rapport.txt").write_text("rapport annuel", encoding="utf-8")
    settings = lambda: SimpleNamespace(files=SimpleNamespace(enabled=True, allowed_folders=[str(allowed)], max_file_mb=20, max_excerpt_chars=8000))
    f = FilesService(settings)
    res = f.search("rapport")
    assert len(res.get("results", [])) >= 1


# --------------------------------------------------------------------------- phase 7 : contrôle PC (mock)
def test_pc_status_and_require_confirmation(tmp_path):
    settings = lambda: SimpleNamespace(pc=SimpleNamespace(enabled=True, allowed_apps={"bloc-notes": "notepad.exe"}, allowed_sites=[], volume_step=10, require_confirmation=True))
    journal = ActionJournal(tmp_path / "j.db")
    pc = PCControlService(settings, journal)
    st = pc.status()
    assert st["enabled"] is True
    assert "bloc-notes" in st["allowed_apps"]
    with pytest.raises(PCControlError) as exc:
        pc.open_app("bloc-notes", confirmed=False)
    assert "confirmation_requise" in str(exc.value)
    res = pc.open_app("bloc-notes", confirmed=True)
    assert res["ok"] is True


def test_pc_app_not_allowed(tmp_path):
    settings = lambda: SimpleNamespace(pc=SimpleNamespace(enabled=True, allowed_apps={}, allowed_sites=[], volume_step=10, require_confirmation=False))
    journal = ActionJournal(tmp_path / "j.db")
    pc = PCControlService(settings, journal)
    with pytest.raises(PCControlError):
        pc.open_app("inconnu.exe", confirmed=True)


# --------------------------------------------------------------------------- phase 7 : empreinte vocale
def test_voice_id_consent_and_enroll(tmp_path):
    settings = lambda: SimpleNamespace(voice_id=SimpleNamespace(enabled=False, match_threshold=0.82, enroll_samples=3, guest_mode=True))
    consent = ConsentManager(tmp_path / "c.json")
    journal = ActionJournal(tmp_path / "j.db")
    vid = VoiceIdentityService(tmp_path / "vid.db", settings, consent, journal)
    st = vid.status()
    assert st["enabled"] is False
    import numpy as np
    samples = [np.zeros(16000, dtype=np.float32) for _ in range(3)]
    with pytest.raises(VoiceIDError):
        vid.enroll("alice", samples, rate=16000, consent_confirmed=True)  # désactivé


def test_voice_id_generate_token():
    tok = generate_token()
    assert isinstance(tok, str) and len(tok) > 20


# --------------------------------------------------------------------------- phase 8 : pont blender (mock)
def test_blender_status_disabled_and_token(tmp_path):
    settings = lambda: SimpleNamespace(blender=SimpleNamespace(enabled=False, host="127.0.0.1", port=8766, token_name="stanley_blender_bridge", timeout_s=5.0, export_subdir="exports"))
    vault = CredentialVault()
    journal = ActionJournal(tmp_path / "j.db")
    bc = BlenderBridgeClient(settings, vault, journal)
    st = bc.status()
    assert st["enabled"] is False
    assert st["free_code_allowed"] is False
    assert st["lab_primary_editor"] is True
    with pytest.raises(BlenderBridgeError) as exc:
        bc.ping()
    assert "pont_blender_desactive" in str(exc.value)


def test_blender_export_requires_confirmation(tmp_path, monkeypatch):
    settings = lambda: SimpleNamespace(blender=SimpleNamespace(enabled=True, host="127.0.0.1", port=8766, token_name="stanley_blender_bridge", timeout_s=5.0, export_subdir="exports"))
    vault = CredentialVault()
    journal = ActionJournal(tmp_path / "j.db")
    bc = BlenderBridgeClient(settings, vault, journal)
    with pytest.raises(BlenderBridgeError) as exc:
        bc.export_glb(name="cube", confirmed=False)
    assert "confirmation_requise:exporter_glb" in str(exc.value)


def test_blender_delete_requires_confirmation(tmp_path):
    settings = lambda: SimpleNamespace(blender=SimpleNamespace(enabled=True, host="127.0.0.1", port=8766, token_name="stanley_blender_bridge", timeout_s=5.0, export_subdir="exports"))
    vault = CredentialVault()
    journal = ActionJournal(tmp_path / "j.db")
    bc = BlenderBridgeClient(settings, vault, journal)
    with pytest.raises(BlenderBridgeError) as exc:
        bc.delete(name="cube", confirmed=False)
    assert "confirmation_requise:supprimer_objet_blender" in str(exc.value)


# --------------------------------------------------------------------------- sécurité : coffre, consentement, journal
def test_credentials_get_set_delete(tmp_path):
    vault = CredentialVault()
    vault.set("stanley_test", "valeur-secrete")
    assert vault.get("stanley_test") == "valeur-secrete"
    vault.delete("stanley_test")
    assert vault.get("stanley_test") is None


def test_consent_grant_revoke_status(tmp_path):
    c = ConsentManager(tmp_path / "consent.json")
    assert c.is_granted("screen_session") is False
    g = c.grant("screen_session", "test")
    assert g["granted"] is True
    assert c.is_granted("screen_session") is True
    existed = c.revoke("screen_session")
    assert existed is True
    assert c.is_granted("screen_session") is False


def test_journal_safe_metadata_only(tmp_path):
    j = ActionJournal(tmp_path / "journal.db", max_entries=10)
    j.log("test_action", metadata={"ok": True, "count": 3})
    entries = j.recent(10)
    assert len(entries) == 1
    assert entries[0]["action"] == "test_action"
    j.clear()
    assert j.recent(10) == []


# --------------------------------------------------------------------------- phase 3 : écran (mock capture)
def test_screen_observer_disabled_and_exclusions(tmp_path):
    import numpy as np
    settings = lambda: SimpleNamespace(screen=SimpleNamespace(enabled=False, session_max_s=60, interval_s=2.0, allow_online=False, exclusions=["keepass", "navigation privee"]))
    consent = ConsentManager(tmp_path / "c.json")
    journal = ActionJournal(tmp_path / "j.db")
    obs = ScreenObserver(settings, journal, consent, capture_func=lambda: np.zeros((10, 10, 3), dtype=np.uint8), foreground_func=lambda: ("keepass.exe", "Mots de passe"))
    st = obs.status()
    assert st["enabled"] is False
    # Quand désactivé, la capture est refusée (pas d'exécution de capture_func).
    with pytest.raises(ScreenObservationError) as exc:
        obs.capture_once(prompt="x")
    assert "capture_ecran_desactivee" in str(exc.value)


def test_screen_observer_exclusion_skip_when_enabled(tmp_path):
    import numpy as np
    settings = lambda: SimpleNamespace(screen=SimpleNamespace(enabled=True, session_max_s=60, interval_s=2.0, allow_online=False, exclusions=["keepass"]))
    consent = ConsentManager(tmp_path / "c.json")
    journal = ActionJournal(tmp_path / "j.db")
    calls = []
    obs = ScreenObserver(settings, journal, consent, capture_func=lambda: (calls.append(1) or np.zeros((10, 10, 3), dtype=np.uint8)), foreground_func=lambda: ("keepass.exe", "Mots de passe"))
    res = obs.capture_once(prompt="x")
    assert res["skipped"] is True
    assert calls == []


def test_screen_observer_consent_online(tmp_path):
    import numpy as np
    settings = lambda: SimpleNamespace(screen=SimpleNamespace(enabled=True, session_max_s=60, interval_s=2.0, allow_online=False, exclusions=[]))
    consent = ConsentManager(tmp_path / "c.json")
    journal = ActionJournal(tmp_path / "j.db")
    calls = []
    obs = ScreenObserver(settings, journal, consent, capture_func=lambda: (calls.append(1) or np.zeros((10, 10, 3), dtype=np.uint8)), foreground_func=lambda: ("notepad.exe", "brouillon"))
    with pytest.raises(ScreenObservationError) as exc:
        obs.capture_once(online=True)
    assert "analyse_en_ligne_desactivee" in str(exc.value)


# --------------------------------------------------------------------------- assistant : suivi et services (intégration légère)
def test_assistant_memory_and_weather(tmp_path):
    from stanley.brain.assistant import Assistant
    from stanley.bus import EventBus
    from stanley.controller import MenuController
    from stanley.memory.store import MemoryStore
    from stanley.scene3d.store import SceneStore

    scene = SceneStore()
    bus = EventBus()
    store = MemoryStore(tmp_path / "m.db")
    settings = SimpleNamespace(
        long_memory=SimpleNamespace(enabled=True, max_items=300, allow_sensitive=False),
        weather=SimpleNamespace(enabled=True),
        agenda=SimpleNamespace(enabled=False),
        screen=SimpleNamespace(enabled=False),
        email=SimpleNamespace(enabled=False),
        web_search=SimpleNamespace(enabled=False),
        files=SimpleNamespace(enabled=False),
        pc=SimpleNamespace(enabled=False),
        blender=SimpleNamespace(enabled=False),
        voice_id=SimpleNamespace(enabled=False),
        experience=SimpleNamespace(streaming_enabled=True, followup_window_s=8.0, barge_in_enabled=True, voice_progressive=True),
    )
    from stanley.services.weather import WeatherService
    from stanley.security.consent import ConsentManager
    from stanley.security.journal import ActionJournal
    lm = LongTermMemory(tmp_path / "lm.db")
    w = WeatherService(timeout_s=2.0)
    consent = ConsentManager(tmp_path / "c.json")
    journal = ActionJournal(tmp_path / "j.db")
    asst = Assistant(store, bus, MenuController(bus), logger=logging.getLogger("t"), scene=scene, long_memory=lm, weather=w, consent=consent, settings_provider=lambda: settings)
    reply = asyncio.run(asst.handle_text("retiens que j'aime le chocolat"))
    assert reply.action == "memory_added"
    reply2 = asyncio.run(asst.handle_text("qu'est-ce que tu sais sur moi ?"))
    assert "chocolat" in reply2.text


def test_stream_chat_model_default():
    import stanley.brain.llm.streaming as stm
    assert stm.DEFAULT_GROQ_MODEL == "openai/gpt-oss-120b"
