"""Phase 2 : modèles 3D détaillés, définitions JSON validées, groupes et détails."""

from __future__ import annotations

import asyncio
import logging

import pytest

from stanley.brain.assistant import Assistant
from stanley.bus import EventBus
from stanley.controller import MenuController
from stanley.memory.store import MemoryStore
from stanley.scene3d.models import (
    MAX_MODEL_PARTS,
    build_detailed_template,
    validate_model_definition,
)
from stanley.scene3d.store import Scene3DError, SceneStore


def _assistant(tmp_path, scene):
    bus = EventBus()
    store = MemoryStore(tmp_path / "m.db")
    return Assistant(store, bus, MenuController(bus), logger=logging.getLogger("test"), scene=scene)


def test_detailed_templates_are_valid_and_named():
    house = build_detailed_template("maison")
    person = build_detailed_template("bonhomme")
    assert house and person
    r_house = validate_model_definition({"parts": house})
    r_person = validate_model_definition({"parts": person})
    assert r_house["valid"], r_house["errors"]
    assert r_person["valid"], r_person["errors"]
    house_names = {p["suffix"] for p in house}
    assert {"murs", "toit_pan_gauche", "toit_pan_droit", "porte", "porte_poignee", "fenetre_vitre", "cheminee"} <= house_names
    person_names = {p["suffix"] for p in person}
    assert {"tete", "cou", "torse", "bras_gauche", "main_droite", "jambe_droite", "pied_gauche", "chaussure_droite"} <= person_names


def test_definition_validation_rejects_bad_shapes_and_too_many_parts():
    floating = validate_model_definition({"parts": [
        {"kind": "box", "suffix": "base", "position": [0, 0.5, 0], "size": [1, 1, 1]},
        {"kind": "sphere", "suffix": "balle", "position": [0, 4, 0], "size": [0.4, 0.4, 0.4]},
    ]})
    assert not floating["valid"]
    assert any("pieces_flottantes" in e for e in floating["errors"])
    assert "balle" in floating["floating"]
    bad_kind = validate_model_definition({"parts": [{"kind": "python_exec", "suffix": "x", "position": [0, 0, 0], "size": [1, 1, 1]}]})
    assert not bad_kind["valid"]
    zero = validate_model_definition({"parts": [{"kind": "box", "suffix": "x", "position": [0, 0, 0], "size": [0, 1, 1]}]})
    assert not zero["valid"]
    too_many = validate_model_definition({"parts": [
        {"kind": "box", "suffix": f"p{i}", "position": [i * 2.0, 0.5, 0], "size": [1, 1, 1]} for i in range(MAX_MODEL_PARTS + 1)
    ]})
    assert not too_many["valid"]
    assert any("trop_de_pieces" in e for e in too_many["errors"])
    duplicate = validate_model_definition({"parts": [
        {"kind": "box", "suffix": "a", "position": [0, 0.5, 0], "size": [1, 1, 1]},
        {"kind": "box", "suffix": "a", "position": [0, 0.5, 0], "size": [1, 1, 1]},
    ]})
    assert not duplicate["valid"]


def test_store_creates_detailed_group_and_loads_roundtrip():
    store = SceneStore()
    result = store.create_procedural_model("maison", name="maison")
    assert result["ok"]
    group = result["group"]
    assert group["kind"] == "group"
    assert len(result["children"]) == 31
    assert all(child["parent_id"] == group["id"] for child in result["children"])
    names = {c["name"] for c in result["children"]}
    assert "maison_porte" in names and "maison_poignee" not in names
    # Persistance/rechargement : les groupes ne sont pas perdus.
    doc = store.export_document()
    other = SceneStore()
    other.load_document(doc)
    assert len(other.state()["objects"]) == len(store.state()["objects"])


def test_group_color_propagates_to_children_and_transform_keeps_children_local():
    store = SceneStore()
    created = store.create_procedural_model("bonhomme", name="bob")
    group_id = created["group"]["id"]
    child = created["children"][0]
    changed = store.set_material(id=group_id, color="#ff3b30")
    assert len(changed["objects"]) == len(created["children"]) + 1
    by_id = {o["id"]: o for o in changed["state"]["objects"]}
    assert by_id[group_id]["material"]["color"] == "#ff3b30"
    assert by_id[child["id"]]["material"]["color"] == "#ff3b30"
    moved = store.move_object(id=group_id, dx=1.0)
    state = moved["state"]
    moved_group = next(o for o in state["objects"] if o["id"] == group_id)
    moved_child = next(o for o in state["objects"] if o["id"] == child["id"])
    assert moved_group["position"][0] == pytest.approx(created["group"]["position"][0] + 1.0)
    assert moved_child["position"] == child["position"]


def test_definition_model_and_add_details_without_recreate():
    store = SceneStore()
    definition = {"name": "tour", "parts": [
        {"kind": "box", "suffix": "socle", "position": [0, 0.5, 0], "size": [1, 1, 1], "color": "#888888"},
        {"kind": "box", "suffix": "corps", "position": [0, 1.5, 0], "size": [0.8, 1.0, 0.8], "color": "#888888"},
    ]}
    created = store.create_model_from_definition(definition)
    assert created["ok"]
    assert len(created["children"]) == 2
    assert created["group"]["template"] == "definition"
    house = store.create_procedural_model("maison", name="maison")
    before = len(store.state()["objects"])
    added = store.add_model_details(id=house["group"]["id"])
    assert added["added"] == 6
    assert len(store.state()["objects"]) == before + 6
    ids = {o["id"] for o in store.state()["objects"]}
    assert house["group"]["id"] in ids
    again = store.add_model_details(id=house["group"]["id"])
    assert again["added"] == 0
    bad = SceneStore()
    with pytest.raises(Scene3DError):
        bad.create_model_from_definition({"parts": [{"kind": "box", "suffix": "x", "position": [0, 100, 0], "size": [1, 1, 1]}]})


def test_voice_commands_paint_detailed_part_and_add_details(tmp_path):
    scene = SceneStore()
    house = scene.create_procedural_model("maison", name="maison")
    assistant = _assistant(tmp_path, scene)
    door = next(c for c in house["children"] if c["name"] == "maison_porte")
    reply = asyncio.run(assistant.handle_text("peins la porte en bleu"))
    assert reply.action == "scene_object_colored"
    objects = scene.state()["objects"]
    door_after = next(o for o in objects if o["id"] == door["id"])
    assert door_after["material"]["color"] == "#0a84ff"
    before = len(objects)
    reply2 = asyncio.run(assistant.handle_text("ajoute plus de détails"))
    assert reply2.action == "model_details"
    assert reply2.data["added"] == 6
    assert len(scene.state()["objects"]) == before + 6
    reply3 = asyncio.run(assistant.handle_text("ajoute encore des détails"))
    assert reply3.action == "model_details"
    assert reply3.data["added"] == 0
