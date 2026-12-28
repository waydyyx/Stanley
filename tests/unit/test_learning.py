"""Tests unitaires de la boucle cognitive d'apprentissage continu."""

from __future__ import annotations

from stanley.audio.lexicon import VoiceLexicon
from stanley.learning import GoldenSuite, LearningEngine
from stanley.skills import SkillStore


def test_learning_episode_recall_decay_and_consolidate(tmp_path):
    now = [10.0]
    engine = LearningEngine(tmp_path / "learning.db", clock=lambda: now[0])
    skills = SkillStore(tmp_path / "skills")

    ep = engine.record_episode(
        "fais une montagne réaliste",
        "Toujours utiliser generate_3d_model pour une montagne réaliste.",
        domain="scene3d",
        utility_score=1.2,
    )
    # Répéter augmente utility_score (>= 1.75 → promue en skill lors de consolidate)
    ep2 = engine.record_episode(
        "montagne détaillée",
        "Toujours utiliser generate_3d_model pour une montagne réaliste.",
        domain="scene3d",
    )
    assert ep2["id"] == ep["id"]
    assert ep2["utility_score"] >= 1.9

    block, ids = engine.recall_lessons("crée une montagne", domain="scene3d")
    assert "generate_3d_model" in block
    assert ids == [ep["id"]]

    # Mauvaise leçon non épinglée → élaguée après baisse d'utilité
    bad = engine.record_episode("test", "Mauvaise règle inutile", domain="dialogue", utility_score=0.2)
    deactivated = engine.adjust_utility(bad["id"], -1.5)
    assert deactivated is not None and deactivated["active"] is False

    rep = engine.consolidate(skills)
    assert rep["promoted"] == 1
    assert rep["pruned_count"] == 1
    assert "generate_3d_model" in skills.get_skill("scene3d-architect")["instructions"]


def test_implicit_undo_and_voice_repeat_and_provider_routing(tmp_path):
    now = [0.0]
    engine = LearningEngine(tmp_path / "learning.db", clock=lambda: now[0])
    lex = VoiceLexicon(tmp_path / "lex.json")

    ep = engine.record_episode("cube bleu", "Utilise bleu foncé", domain="scene3d", utility_score=0.0)
    engine.note_action("fais un cube", "scene_created", domain="scene3d", episode_ids=[ep["id"]], provider="gemini")
    now[0] = 5.0
    undo_ep = engine.observe_undo()
    assert undo_ep is not None
    assert undo_ep["failure_kind"] == "implicit_undo"

    # Répétition vocale < 15s après échec → apprentissage alias
    now[0] = 20.0
    engine.observe_voice_turn("ouvre la mette", succeeded=False, lexicon=lex)
    now[0] = 25.0
    rep_ep = engine.observe_voice_turn("ouvre la note", succeeded=True, lexicon=lex)
    assert rep_ep is not None
    assert lex.apply_corrections("ouvre la mette")[0] == "ouvre la note"

    # Routage adaptatif favorise le fournisseur avec le meilleur taux réel
    for _ in range(4):
        engine.record_provider_outcome("ollama", "scene3d", ok=True, latency_ms=120.0)
        engine.record_provider_outcome("groq", "scene3d", ok=False, latency_ms=300.0)
    order = engine.recommended_provider_order("scene3d", ["groq", "gemini", "ollama"])
    assert order[0] == "ollama"


def test_golden_suite_dedup_and_eval(tmp_path):
    gs = GoldenSuite(tmp_path / "golden.json")
    c1 = gs.add_case("crée une montagne", domain="scene3d", expected_tool="generate_3d_model")
    c2 = gs.add_case("crée une montagne", domain="scene3d", expected_tool="generate_3d_model", note="maj")
    assert c1["id"] == c2["id"]
    assert len(gs.list_cases()) == 1

    res = gs.evaluate_cases(lambda c: (c.get("expected_tool") == "generate_3d_model", "ok"))
    assert res["ok"] is True
    assert res["passed"] == 1
