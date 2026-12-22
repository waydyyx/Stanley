"""Tests de la mémoire SQLite (messages + notes)."""

from __future__ import annotations

import pytest

from stanley.memory.store import MemoryStore


@pytest.fixture()
def store(tmp_path):
    return MemoryStore(tmp_path / "test.db")


def test_add_and_recent_messages(store):
    store.add_message("user", "bonjour")
    store.add_message("assistant", "salut", provider="groq", model="x", latency_ms=12.5)
    msgs = store.recent_messages(10)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["content"] == "salut"
    assert msgs[1]["provider"] == "groq"


def test_recent_messages_order_and_limit(store):
    for i in range(8):
        store.add_message("user", f"m{i}")
    msgs = store.recent_messages(3)
    assert [m["content"] for m in msgs] == ["m5", "m6", "m7"]


def test_notes_lifecycle(store):
    note_id = store.add_note("acheter du pain")
    assert store.list_notes() == [{"id": note_id, "ts": store.list_notes()[0]["ts"], "content": "acheter du pain"}]
    assert store.delete_note(note_id) is True
    assert store.delete_note(note_id) is False
    assert store.list_notes() == []


def test_delete_all_notes(store):
    store.add_note("a")
    store.add_note("b")
    assert store.delete_all_notes() == 2
    assert store.stats()["notes"] == 0


def test_add_note_empty_rejected(store):
    with pytest.raises(ValueError):
        store.add_note("   ")


def test_stats_and_clear_messages(store):
    store.add_message("user", "a")
    store.add_message("assistant", "b")
    store.add_note("n")
    assert store.stats() == {"messages": 2, "notes": 1}
    assert store.clear_messages() == 2
    assert store.count_messages() == 0


def test_persistence_across_instances(tmp_path):
    path = tmp_path / "test.db"
    MemoryStore(path).add_message("user", "hello")
    MemoryStore(path).add_note("note persistée")
    assert MemoryStore(path).recent_messages(5)[0]["content"] == "hello"
