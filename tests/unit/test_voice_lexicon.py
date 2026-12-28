"""Tests unitaires du lexique vocal Whisper auto-apprenant."""

from __future__ import annotations

import asyncio
import logging

import pytest

from stanley.audio.lexicon import VoiceLexicon
from stanley.brain.assistant import Assistant, LLMReply
from stanley.bus import EventBus
from stanley.controller import MenuController
from stanley.memory.store import MemoryStore


def test_lexicon_prompt_replacements_and_ram_recent(tmp_path):
    path = tmp_path / "voice_lexicon.json"
    lex = VoiceLexicon(path)
    lex.add_word("BlenderBridge")
    prompt = lex.build_whisper_prompt("Stanley, scène 3D")
    assert "BlenderBridge" in prompt
    assert "TRELLIS" in prompt

    lex.set_replacement("trélisse", "TRELLIS")
    fixed, applied = lex.apply_corrections("lance trélisse sur la montagne")
    assert fixed == "lance TRELLIS sur la montagne"
    assert applied == [{"heard": "trélisse", "meant": "TRELLIS"}]

    lex.record_transcript("trélisse test", fixed, 0.82)
    assert lex.last_raw_transcript() == "trélisse test"
    # Jamais écrit sur disque
    raw_json = path.read_text(encoding="utf-8")
    assert "trélisse test" not in raw_json

    lex.remove_replacement("trélisse")
    assert lex.apply_corrections("trélisse")[0] == "trélisse"


def test_assistant_voice_correction_and_alias(tmp_path):
    bus = EventBus()
    store = MemoryStore(tmp_path / "mem.db")
    menu = MenuController(bus)
    lex = VoiceLexicon(tmp_path / "lex.json")
    lex.record_transcript("quelle eure", "quelle eure", 0.5)

    async def fake_llm(messages, **kwargs):
        return LLMReply(text="ok", provider="fake", model="m1", latency_ms=1.0)

    assistant = Assistant(
        store, bus, menu,
        logger=logging.getLogger("test"),
        llm_chat=fake_llm,
        voice_lexicon=lex,
    )

    r1 = asyncio.run(assistant.handle_text("quand tu entends stade lait je veux dire Stanley"))
    assert r1.action == "voice_alias_saved"
    assert lex.apply_corrections("bonjour stade lait")[0] == "bonjour Stanley"

    r2 = asyncio.run(assistant.handle_text("ajoute Houdini à ton vocabulaire"))
    assert r2.action == "voice_word_saved"
    assert "Houdini" in lex.snapshot()["vocabulary"]

    # Même si VoiceService a enregistré "non j'ai dit quelle heure" juste avant handle_text,
    # exclude ignore la phrase de correction elle-même et cible bien "quelle eure".
    lex.record_transcript("non j'ai dit quelle heure", "non j'ai dit quelle heure", 0.9)
    r3 = asyncio.run(assistant.handle_text("non j'ai dit quelle heure", source="voice"))
    assert "Corrigé (« quelle heure »)" in r3.text
    assert r3.action == "time"
    assert lex.apply_corrections("quelle eure")[0] == "quelle heure"

    # Un alias existant peut être mis à jour sans être réécrit avant _RE_VOICE_ALIAS
    r4 = asyncio.run(assistant.handle_text("quand tu entends stade lait je veux dire SuperStanley"))
    assert r4.action == "voice_alias_saved"
    assert lex.apply_corrections("stade lait")[0] == "SuperStanley"

    # "corrige ma note en français" ne doit JAMAIS être intercepté comme alias vocal
    store.add_note("bonjour tout le monde")
    r5 = asyncio.run(assistant.handle_text("corrige ma dernière note"))
    assert r5.action != "voice_alias_saved"
    assert "ma dernière note" not in lex.snapshot()["replacements"]
