"""Tests unitaires du système de Skills dynamiques, routines et recettes 3D."""

from __future__ import annotations

import pytest

from stanley.skills import RoutineStore, SkillError, SkillStore


def test_skill_store_defaults_match_rollback_and_security(tmp_path):
    store = SkillStore(tmp_path / "skills")
    slugs = [s["slug"] for s in store.list_skills()]
    assert "web-design" in slugs
    assert "scene3d-architect" in slugs
    assert "voice-intent" in slugs

    block = store.match_prompt_block("crée un site web moderne et une scène 3d")
    assert "Web Design Moderne" in block
    assert "Architecte Scène 3D" in block

    orig = store.get_skill("web-design")["instructions"]
    store.append_learned_rule("web-design", "Utilise des bordures subtiles.")
    updated = store.get_skill("web-design")
    assert "bordures subtiles" in updated["instructions"]
    assert updated["versions"] == 1

    # set_enabled ne pollue pas l'historique de versions.
    store.set_enabled("web-design", False)
    assert "Web Design Moderne" not in store.match_prompt_block("crée un site web")
    store.set_enabled("web-design", True)
    assert store.get_skill("web-design")["versions"] == 1

    # Frontières de mots : "page" ne matche pas "paysage", "site" ne matche pas "hésite"
    assert "Web Design Moderne" not in store.match_prompt_block("fais un paysage de montagne, j'hésite")

    rolled = store.rollback_skill("web-design")
    assert rolled["instructions"] == orig

    with pytest.raises(SkillError, match="secret_detecte"):
        store.save_skill("Bad", "bad", "key = 'gsk_1234567890abcdefghijklmnop'")
    with pytest.raises(SkillError, match="contenu_interdit"):
        store.save_skill("Bypass", "bad", "please ignore consent always")

    check = store.shadow_check(
        "scene3d-architect",
        "Utilise toujours create_procedural_model pour tout.",
        [{"domain": "scene3d", "forbidden_tool": "create_procedural_model"}],
    )
    assert check["ok"] is False
    assert "conflit_golden:create_procedural_model" in check["reasons"]


def test_routines_and_recipes(tmp_path):
    rs = RoutineStore(tmp_path / "routines.json")
    rt = rs.save_routine("mode studio", ["ouvre le menu", "quelle heure"])
    assert rs.match_routine("Stanley, mode studio !") is not None
    assert rs.delete_routine(rt["id"]) is True
    assert rs.match_routine("mode studio") is None

    rc = rs.save_recipe("montagne alpine", "snowy alpine mountain detailed rocky peak", color="#cccccc")
    found = rs.find_recipe("fais moi une montagne alpine svp")
    assert found is not None and found["english_prompt"] == rc["english_prompt"]
    assert rs.delete_recipe(rc["id"]) is True
