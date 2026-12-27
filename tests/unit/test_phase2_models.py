"""Phase 2 : modèles 3D détaillés, définitions JSON validées, groupes et détails."""

from __future__ import annotations

import asyncio
import logging

import pytest

from stanley.brain.assistant import Assistant
from stanley.bus import EventBus
from stanley.controller import MenuController
from stanley.memory.store import MemoryStore
from stanley.scene3d.generation import GenerationService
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
    roof = {p["suffix"]: p for p in house if p["suffix"].startswith("toit_")}
    assert roof["toit_pan_gauche"]["rotation"][2] == 35
    assert roof["toit_pan_droit"]["rotation"][2] == -35
    assert roof["toit_faitage"]["position"][1] == pytest.approx(3.76)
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
    assert len(result["children"]) == 36
    assert all(child["parent_id"] == group["id"] for child in result["children"])
    names = {c["name"] for c in result["children"]}
    assert "maison_porte" in names and "maison_poignee" not in names
    # Persistance/rechargement : les groupes ne sont pas perdus.
    doc = store.export_document()
    other = SceneStore()
    other.load_document(doc)
    assert len(other.state()["objects"]) == len(store.state()["objects"])


def test_prompt_village_cree_un_bourg_complet_avec_plusieurs_maisons():
    store = SceneStore()
    result = GenerationService(store).generate_text("Fais-moi un village médiéval avec une rue")
    state = result["state"]
    village = result["group"]
    groups = [obj for obj in state["objects"] if obj["parent_id"] == village["id"] and obj["kind"] == "group"]

    assert result["template"] == "village"
    assert len([obj for obj in groups if obj["template"] == "maison"]) == 6
    assert len([obj for obj in groups if obj["template"] == "arbre"]) == 4
    assert len(state["objects"]) > 300
    assert "puits" in result["note"]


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


def test_prompt_montagne_cree_un_massif_detaille_et_add_details():
    from stanley.scene3d.models import build_extra_details

    mountain = build_detailed_template("montagne")
    assert mountain is not None
    report = validate_model_definition({"parts": mountain})
    assert report["valid"], report["errors"]
    assert len(mountain) >= 30

    store = SceneStore()
    result = GenerationService(store).generate_text("fais une montagne avec de la neige")
    assert result["template"] == "montagne"
    names = {c["name"] for c in result["children"]}
    assert any("pic_principal" in n for n in names)
    assert any("neige_pic_principal" in n for n in names)
    assert any("sapin_tronc_" in n for n in names)

    added = store.add_model_details(id=result["group"]["id"])
    assert added["added"] >= 5
    assert build_extra_details("inconnu", set()) == []


def test_adapter_backend_importe_glb_et_refuse_url_distante(tmp_path, monkeypatch):
    import base64

    from stanley.scene3d.generation import AdapterBackend

    fake_glb = b"glTF\x02\x00\x00\x00" + b"\x00" * 16
    b64 = base64.b64encode(fake_glb).decode("ascii")
    monkeypatch.delenv("STANLEY_COMFY_URL", raising=False)
    monkeypatch.setenv("STANLEY_3D_GEN_URL", "http://127.0.0.1:8189/generate")

    store = SceneStore()
    service = GenerationService(store, models_dir=tmp_path)
    monkeypatch.setattr(
        service.adapter,
        "_invoke",
        lambda payload, hint: service.adapter._parse_response({"glb_base64": b64, "filename": "dragon"}, hint),
    )

    # Prompt hors template -> utilise automatiquement l'adaptateur externe
    res = service.generate_text("fais un dragon volant")
    assert res["ok"] is True
    assert res["model_3d_genere_par_ia"] is True
    assert res["model_url"].startswith("/api/scene3d/models/dragon_")
    saved_name = res["model_url"].split("/")[-1]
    assert (tmp_path / saved_name).read_bytes() == fake_glb
    assert res["objects"][0]["kind"] == "imported"

    # Sécurité : URL non locale refusée
    bad = AdapterBackend(models_dir=tmp_path)._parse_response(
        {"glb_url": "https://example.com/evil.glb"}, "evil"
    )
    assert bad.ok is False
    assert bad.error == "url_glb_non_locale"


def test_comfy_trellis_graph_et_client_simule(tmp_path, monkeypatch):
    import httpx

    from stanley.scene3d.generation import AdapterBackend, _build_comfy_trellis_graph

    g_txt = _build_comfy_trellis_graph(prompt="medieval sword", seed=10)
    assert g_txt["1"]["class_type"] == "CheckpointLoaderSimple"
    assert g_txt["39"]["class_type"] == "SaveGLB"

    g_img = _build_comfy_trellis_graph(uploaded_image="in.png", seed=10)
    assert "1" not in g_img and g_img["8"]["class_type"] == "LoadImage"

    fake_glb = b"glTF\x02\x00\x00\x00" + b"\x00" * 16

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            return httpx.Response(200, json={"system": {}})
        if request.url.path == "/prompt":
            return httpx.Response(200, json={"prompt_id": "p1"})
        if request.url.path == "/history/p1":
            return httpx.Response(
                200,
                json={
                    "p1": {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {"39": {"3d": [{"filename": "stanley_00001_.glb", "subfolder": "3d", "type": "output"}]}},
                    }
                },
            )
        if request.url.path == "/view":
            return httpx.Response(200, content=fake_glb)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real_client(transport=transport))
    monkeypatch.setattr("time.sleep", lambda _s: None)
    monkeypatch.setenv("STANLEY_COMFY_URL", "http://127.0.0.1:8188")

    backend = AdapterBackend(models_dir=tmp_path)
    out = backend.generate_text("wooden chest")
    assert out.ok is True
    assert out.method == "comfyui_trellis2"
    assert out.model_url and out.model_url.startswith("/api/scene3d/models/wooden_chest_")

    # Sécurité : ComfyUI distant refusé
    monkeypatch.setenv("STANLEY_COMFY_URL", "http://evil.example.com:8188")
    assert AdapterBackend(models_dir=tmp_path).generate_text("x").error == "comfy_url_non_locale"


def test_unload_ollama_vram_envoie_keep_alive_zero(tmp_path, monkeypatch):
    import json
    import httpx

    from stanley.scene3d.generation import AdapterBackend

    calls: list[tuple[str, dict | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        calls.append((request.url.path, body))
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b"}]})
        return httpx.Response(200, json={})

    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        AdapterBackend(models_dir=tmp_path)._unload_ollama_vram(client)

    assert ("/api/ps", None) in calls
    assert ("/api/generate", {"model": "qwen3.5:9b", "keep_alive": 0}) in calls


def test_comfy_autostart_demarre_et_arrete_proprement(tmp_path, monkeypatch):
    import httpx
    import subprocess

    from stanley.scene3d import generation as gen_mod

    state = {"stats_calls": 0, "started": False, "terminated": False}
    popen_calls: list[tuple[list[str], str]] = []

    class FakeProc:
        def poll(self):
            return None if not state["terminated"] else 0

        def terminate(self):
            state["terminated"] = True

        def wait(self, timeout=3.0):
            return 0

        def kill(self):
            state["terminated"] = True

    def fake_discover(port: int, host: str = "127.0.0.1"):
        return (
            ["python.exe", "-s", "main.py", "--listen", host, "--port", str(port), "--extra-model-paths-config", "cfg.yaml"],
            tmp_path,
        )

    def fake_popen(cmd, cwd=None, stdout=None, stderr=None, creationflags=0):
        popen_calls.append((list(cmd), str(cwd)))
        state["started"] = True
        return FakeProc()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/system_stats":
            state["stats_calls"] += 1
            if state["started"]:
                return httpx.Response(200, json={"system": {}})
            return httpx.Response(503)
        return httpx.Response(404)

    monkeypatch.setattr(gen_mod, "_discover_comfy_launch", fake_discover)
    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    monkeypatch.setattr("time.sleep", lambda _s: None)
    monkeypatch.setenv("STANLEY_COMFY_URL", "http://127.0.0.1:8188")
    monkeypatch.setenv("STANLEY_COMFY_AUTOSTART", "1")

    backend = gen_mod.AdapterBackend(models_dir=tmp_path)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert backend._ensure_comfy_running(client, timeout_s=5.0) is True

    assert len(popen_calls) == 1
    cmd = popen_calls[0][0]
    assert "--port" in cmd and "8188" in cmd
    assert "--extra-model-paths-config" in cmd

    backend.stop_comfy()
    assert state["terminated"] is True
