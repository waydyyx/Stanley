import numpy as np

import pytest

from stanley.scene3d.store import SceneStore, SceneLibrary, Scene3DError


def test_scene_store_crud():
    store = SceneStore()
    r = store.create_primitive("box", name="cube1", color="#ff0000")
    assert r["ok"]
    obj = r["object"]
    assert obj["name"] == "cube1"
    assert obj["kind"] == "box"
    p = store.get_object_properties(id=obj["id"])
    assert p["ok"]
    assert p["object"]["name"] == "cube1"
    lst = store.get_scene_objects()
    assert len(lst["objects"]) == 1
    # move_object retourne "objects" (liste)
    r = store.move_object(id=obj["id"], dx=1.0, dy=0.0, dz=0.0)
    assert r["ok"]
    assert r["objects"][0]["position"][0] == 1.0
    r = store.rotate_object(id=obj["id"], axis="y", degrees=90)
    assert r["ok"]
    r = store.scale_object(id=obj["id"], factor=2.0)
    assert r["ok"]
    assert r["objects"][0]["scale"] == [2.0, 2.0, 2.0]
    r = store.set_material(id=obj["id"], color="#0000ff", opacity=0.5, roughness=0.3)
    assert r["ok"]
    assert r["objects"][0]["material"]["color"] == "#0000ff"
    assert r["objects"][0]["material"]["opacity"] == 0.5
    r = store.select_object(id=obj["id"])
    assert r["ok"]
    assert r["selected_id"] == obj["id"]
    assert store.undo().get("last_operation") == "undo"
    assert store.redo().get("last_operation") == "redo"
    r = store.delete_object(id=obj["id"])
    assert r["ok"]
    assert len(store.get_scene_objects()["objects"]) == 0


def test_scene_store_procedural():
    store = SceneStore()
    r = store.create_procedural_model("robot", name="rob")
    assert r["ok"]
    assert r["group"] is not None
    assert len(r["children"]) > 0
    assert store.state()["selected_id"] == r["group"]["id"]


def test_scene_store_undo_redo_empty():
    store = SceneStore()
    with pytest.raises(Scene3DError):
        store.undo()
    with pytest.raises(Scene3DError):
        store.redo()


def test_scene_store_export_load():
    store = SceneStore()
    store.create_primitive("sphere", name="boule")
    doc = store.export_document()
    assert doc["scene"] == "scene"
    assert len(doc["objects"]) == 1
    store2 = SceneStore()
    store2.load_document(doc)
    assert len(store2.get_scene_objects()["objects"]) == 1


def test_scene_library(tmp_path):
    store = SceneStore()
    lib = SceneLibrary(store, str(tmp_path))
    store.create_primitive("box", name="c1")
    res = lib.save_scene("ma-scene")
    assert res["ok"]
    assert res["scene"] == "ma-scene"
    assert res["objects"] == 1
    listed = lib.list_scenes()
    assert any(s["name"] == "ma-scene" for s in listed)
    store2 = SceneStore()
    lib2 = SceneLibrary(store2, str(tmp_path))
    r = lib2.load_scene("ma-scene")
    assert r["ok"]
    assert r["scene"] == "ma-scene"
    assert r["objects"] == 1  # "objects" est un compteur (int)
    assert lib.delete_scene("ma-scene") is True


def test_scene_store_update_object():
    store = SceneStore()
    r = store.create_primitive("box", name="c1")
    oid = r["object"]["id"]
    r = store.update_object(oid, position=[2, 3, 4], color="#00ff00", size=[1, 2, 3])
    assert r["ok"]
    o = r["object"]
    assert o["position"] == [2.0, 3.0, 4.0]
    assert o["material"]["color"] == "#00ff00"
    assert o["size"] == [1.0, 2.0, 3.0]
    assert store.state()["revision"] > 0


def test_scene_store_mode():
    store = SceneStore()
    assert store.set_mode("lab")["ok"]
    assert store.set_mode("ar_cam")["ok"]
    assert store.set_mode("ar_screen")["ok"]
    with pytest.raises(Scene3DError):
        store.set_mode("inconnu")


def test_scene_store_group_align():
    store = SceneStore()
    a = store.create_primitive("box", name="a")["object"]
    b = store.create_primitive("box", name="b")["object"]
    g = store.group_objects(objects=[a["id"], b["id"]], name="g1")
    assert g["ok"]
    assert g["group"] is not None
    r = store.align_objects(objects=[a["id"], b["id"]], axis="x", spacing=1.0)
    assert r["ok"]


def test_scene_store_duplicate():
    store = SceneStore()
    a = store.create_primitive("sphere", name="s1")["object"]
    d = store.duplicate_object(id=a["id"], offset=[1, 0, 0])
    assert d["ok"]
    assert len(store.get_scene_objects()["objects"]) == 2


def test_scene_store_child_primitive_in_group():
    store = SceneStore()
    model = store.create_procedural_model("bonhomme", name="bob")
    group = model["group"]
    r = store.create_primitive("sphere", name="nez", parent=group["id"], position=[0, 0.2, 0.1])
    child = r["object"]
    assert child["parent_id"] == group["id"]
    objects = store.state()["objects"]
    assert any(o["id"] == child["id"] and o["parent_id"] == group["id"] for o in objects)
    assert r["state"]["selected_id"] == child["id"]
    assert store.delete_object(id=group["id"])["ok"]
    remaining = store.state()["objects"]
    assert all(o["id"] != child["id"] for o in remaining)
