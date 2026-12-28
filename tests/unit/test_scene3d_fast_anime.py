"""Tests rapides : génération 3D fast/anime Blue Protocol et aperçu asynchrone."""

from __future__ import annotations

import time

from stanley.scene3d.generation import GeneratedModel, GenerationService, _build_comfy_trellis_graph
from stanley.scene3d.store import SceneStore


def test_comfy_graph_fast_anime_blue_protocol_defaults():
    g = _build_comfy_trellis_graph(prompt="fantasy sword")
    pos = g["2"]["inputs"]["text"]
    assert "Blue Protocol Star Resonance" in pos
    assert "Wuthering Waves" in pos
    assert g["22"]["inputs"]["steps"] == 8
    assert g["34"]["inputs"]["target_face_count"] == 10000
    assert g["36"]["inputs"]["resolution"] == 512
    assert g["37"]["inputs"]["texture_size"] == 512

    g_real = _build_comfy_trellis_graph(prompt="photorealistic wooden chair")
    assert "Blue Protocol" not in g_real["2"]["inputs"]["text"]

    g_high = _build_comfy_trellis_graph(prompt="crystal staff", quality="high")
    assert g_high["22"]["inputs"]["steps"] == 12
    assert g_high["34"]["inputs"]["target_face_count"] == 25000


def test_async_swap_places_instant_placeholder_then_replaces_with_glb():
    store = SceneStore()
    svc = GenerationService(store)
    svc.adapter.comfy_url = "http://127.0.0.1:8188"

    def fake_gen(prompt: str) -> GeneratedModel:
        time.sleep(0.05)
        return GeneratedModel(ok=True, method="comfyui_trellis2", model_url="/api/scene3d/models/test.glb")

    svc.adapter.generate_text = fake_gen  # type: ignore[method-assign]
    t0 = time.perf_counter()
    res = svc.generate_text("anime lantern", name="lantern", async_swap=True)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0
    assert res["ok"] is True
    assert res["pending"] is True
    pid = res["objects"][0]["id"]
    assert store.get_object_properties(id=pid)["object"]["kind"] == "sphere"

    svc._bg_pool.shutdown(wait=True)
    updated = store.get_object_properties(id=pid)["object"]
    assert updated["kind"] == "imported"
    assert updated["model_url"] == "/api/scene3d/models/test.glb"
