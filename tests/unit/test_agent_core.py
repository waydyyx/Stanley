"""Tests des briques agent : mémoire visuelle, scène, pointage, caméra, LED, outils."""

from __future__ import annotations

import asyncio
import logging
import threading
import time

import numpy as np
import pytest

from stanley.agent.loop import StanleyAgent, parse_agent_output
from stanley.agent.tools import AgentContext, build_tool_registry
from stanley.brain.assistant import Assistant, LLMReply
from stanley.bus import EventBus
from stanley.config import AgentSettings, Settings
from stanley.controller import MenuController
from stanley.memory.store import MemoryStore
from stanley.memory.visual import VisualMemory
from stanley.vision.camera_manager import CameraManager, Priority
from stanley.vision.camera_ptz import UvcCameraController
from stanley.vision.led import LedController
from stanley.vision.pointing import PointingObservation, detect_pointing, match_pointed_objects
from stanley.vision.scene import (
    SceneAnalysis,
    SceneChangeDetector,
    SceneObject,
    frame_signature,
    parse_scene,
    signature_distance,
)


def _frame(value: int = 0) -> np.ndarray:
    return np.full((48, 64, 3), value, dtype=np.uint8)


# ------------------------------------------------------------------ mémoire
def test_memoire_visuelle_structuree_persistante_et_verification(tmp_path):
    path = tmp_path / "mem.db"
    mem = VisualMemory(path)
    obj = mem.remember(
        "Clavier mécanique",
        description="clavier noir rétroéclairé",
        location="bureau à droite",
        cx=0.7,
        cy=0.6,
        confidence=0.8,
        user_info="offert par Léa",
        pan=12.0,
        tilt=-5.0,
    )
    assert obj.id > 0
    # Une nouvelle observation plus faible ne doit pas effacer l'info utilisateur.
    updated = mem.remember("Clavier mécanique", description="", location="", cx=0.4, confidence=0.45)
    assert updated.user_info == "offert par Léa"
    assert updated.description == "clavier noir rétroéclairé"
    assert updated.seen_count == 2
    assert updated.cx == pytest.approx(0.4)
    assert len(mem.recent(10)) >= 2
    assert len(mem.recent_session(10)) >= 2

    found = mem.search("clavier")
    assert found and found[0].name == "Clavier mécanique"
    assert mem.get("clavier").name == "Clavier mécanique"

    verified = mem.verify("Clavier mécanique", cx=0.5, cy=0.5, confidence=0.9, pan=15.0)
    assert verified is not None
    assert verified.last_checked is not None
    assert verified.missed_count == 0
    missed = mem.touch_missed("Clavier mécanique")
    assert missed is not None and missed.missed_count == 1

    # Réouverture : persistance SQLite.
    mem2 = VisualMemory(path)
    assert mem2.get("Clavier mécanique").user_info == "offert par Léa"
    stats = mem2.stats()
    assert stats["objects"] == 1
    assert stats["observations"] >= 2

    # Session éphémère en RAM non persistée.
    mem2.remember("Tasse", persistent=False)
    assert mem2.get("Tasse") is not None
    mem3 = VisualMemory(path)
    assert mem3.get("Tasse") is None

    cleared = mem2.clear(include_persistent=True)
    assert cleared["persistent_cleared"] >= 1
    assert mem2.stats()["objects"] == 0


def test_memoire_visuelle_actualisation_depuis_scene(tmp_path):
    mem = VisualMemory(tmp_path / "m.db")
    scene_objects = [
        {"name": "Souris", "description": "souris blanche", "location": "bureau", "cx": 0.5, "cy": 0.5, "confidence": 0.9},
        {"name": "Personne", "description": "visage", "cx": 0.2, "cy": 0.2, "confidence": 0.99},
        {"name": "Objet flou", "description": "", "cx": 0.1, "cy": 0.1, "confidence": 0.2},
    ]
    updated = mem.update_from_scene(scene_objects, pan=3.0, tilt=1.0, min_confidence=0.55)
    names = [o["name"] for o in updated]
    assert names == ["Souris"]
    saved = mem.get("Souris")
    assert saved.last_pan == 3.0 and saved.cx == 0.5


# ------------------------------------------------------------- scène / VLM
def test_parse_scene_json_robuste_et_changement():
    raw = """```json
    {"description": "Un bureau avec un clavier.", "person_present": false, "interesting": true,
     "uncertainty": "",
     "objects": [{"name": "clavier", "description": "noir", "location": "bureau à droite",
                  "cx": 0.8, "cy": 0.55, "confidence": 0.84, "interesting": true},
                 {"nom": "lit", "emplacement": "à gauche", "confiance": 0.9}]}
    ```"""
    scene = parse_scene(raw)
    assert scene.description.startswith("Un bureau")
    assert scene.interesting is True and scene.person_present is False
    assert [o.name for o in scene.objects] == ["clavier", "lit"]
    assert scene.objects[0].cx == pytest.approx(0.8)
    assert scene.objects[1].cx == pytest.approx(0.25)  # "à gauche"
    assert scene.objects[1].confidence == pytest.approx(0.9)

    # Réponse brute Ollama ou texte non JSON.
    assert parse_scene({"message": {"content": '{"description": "ok", "objects": []}'}}).description == "ok"
    assert parse_scene("pas de json").description == ""

    det = SceneChangeDetector(threshold=0.05, min_interval_s=1.0)
    f1 = _frame(10)
    f2 = _frame(240)
    assert det.should_analyze(f1, now=0.0) is True
    assert det.should_analyze(f2, now=0.5) is False   # trop tôt
    assert det.should_analyze(f1, now=2.0) is False   # identique
    assert det.should_analyze(f2, now=2.0) is True    # changé
    assert signature_distance(frame_signature(f1), frame_signature(f2)) > 0.05


# ------------------------------------------------------------------ pointage
def _pointing_landmarks() -> np.ndarray:
    aspect = 4.0 / 3.0
    pts = np.zeros((21, 3), dtype=float)
    wrist = (0.25, 0.5)

    def put(i: int, x_units: float, y_units: float) -> None:
        pts[i] = [wrist[0] + x_units / aspect, wrist[1] + y_units, 0.0]

    put(0, 0.0, 0.0)
    # Index tendu vers la droite (en unités hauteur).
    put(5, 0.10, 0.0)
    put(6, 0.22, 0.0)
    put(7, 0.32, 0.0)
    put(8, 0.42, 0.0)
    # Trois autres doigts repliés près de la paume.
    for base, (mcp_x, tip_x) in zip((9, 13, 17), ((-0.10, -0.04), (-0.12, -0.05), (-0.14, -0.06)), strict=True):
        put(base, mcp_x, -0.06)
        put(base + 1, mcp_x - 0.02, -0.04)
        put(base + 2, mcp_x - 0.01, -0.02)
        put(base + 3, tip_x, -0.02)
    return pts


def test_pointage_index_tendu_et_ambiguite():
    lm = _pointing_landmarks()
    pointing = detect_pointing(lm, score=0.95, aspect=4.0 / 3.0)
    assert pointing.present is True
    assert pointing.confidence > 0.6
    assert pointing.direction_x > 0.7 and abs(pointing.direction_y) < 1e-6

    objects = [
        {"name": "Souris", "cx": 0.80, "cy": 0.50, "confidence": 0.9},
        {"name": "Clavier", "cx": 0.80, "cy": 0.54, "confidence": 0.9},
    ]
    match = match_pointed_objects(pointing, objects, cone_deg=18.0, ambiguity_margin=0.12)
    assert match["pointing_present"] is True
    assert match["primary"] is not None
    assert match["ambiguous"] is True  # deux objets quasi alignés

    single = match_pointed_objects(pointing, objects[:1], cone_deg=18.0)
    assert single["primary"]["name"] == "Souris"
    assert single["ambiguous"] is False

    # Index non tendu (bout confondu avec le poignet).
    folded = lm.copy()
    folded[8] = folded[0]
    assert detect_pointing(folded).present is False
    # Confiance trop faible.
    assert match_pointed_objects(PointingObservation(True, confidence=0.2), objects, min_confidence=0.5)["primary"] is None


# ---------------------------------------------------------------- caméra
def test_gestionnaire_camera_priorites_preemption_urgence_et_concurrence(tmp_path):
    now = [0.0]
    raw = UvcCameraController()
    manager = CameraManager(raw, clock=lambda: now[0], manual_hold_s=1.5, explicit_hold_s=2.5)

    ok = manager.move(owner="follow", priority=Priority.FOLLOW, pan=5.0)
    assert ok["ok"] is True
    denied = manager.move(owner="explore", priority=Priority.EXPLORATION, pan=10.0)
    assert denied["ok"] is False and "priorite_superieure" in denied["reason"]

    # Manuel préempte le suivi et vide les ordres en attente.
    manual = manager.move_manual(pan=-4.0)
    assert manual["ok"] is True and manual["preempted"] is True
    assert raw.pending_count == 1
    assert raw.position.pan == pytest.approx(1.0)  # relatif : 5 + (-4)

    # Le suivi est refusé pendant le bail manuel.
    assert manager.move(owner="follow", priority=Priority.FOLLOW, pan=5.0)["ok"] is False
    now[0] = 2.0  # bail manuel expiré
    follow_again = manager.move(owner="follow", priority=Priority.FOLLOW, pan=3.0)
    assert follow_again["ok"] is True
    assert raw.position.pan == pytest.approx(4.0)

    # Arrêt d'urgence : tout mouvement autonome/agent est refusé.
    state = manager.emergency_stop("test")
    assert state["emergency"] is True
    assert manager.move(owner="explore", priority=Priority.EXPLORATION, pan=5.0)["ok"] is False
    assert manager.move(owner="agent", priority=Priority.EXPLICIT, pan=5.0)["ok"] is False
    assert manager.move(owner="conv", priority=Priority.CONVERSATION, pan=5.0)["ok"] is False
    assert manager.move_manual(pan=1.0)["ok"] is True  # manuel explicite encore permis
    manager.resume("test")
    assert manager.is_emergency is False
    assert manager.move(owner="explore", priority=Priority.EXPLORATION, pan=5.0)["ok"] is True

    # Concurrence : un seul propriétaire accordé pour une même priorité.
    mgr2 = CameraManager(UvcCameraController(), clock=lambda: 0.0)
    barrier = threading.Barrier(6)
    results: list[bool] = []
    lock = threading.Lock()

    def worker(idx: int) -> None:
        barrier.wait()
        res = mgr2.acquire(f"worker{idx}", Priority.EXPLORATION, ttl_s=10.0)
        with lock:
            results.append(bool(res["ok"]))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 1
    assert mgr2.state()["priority"] == "exploration"


# --------------------------------------------------------------------- LED
def test_led_honnete_non_supportee_puis_backend_simule():
    pixy = LedController(device_name="EMEET PIXY")
    st = pixy.get_status()
    assert st["supported"] is False and st["applied"] is False
    res = pixy.set_state("follow")
    assert res["ok"] is True
    assert res["requested_state"] == "follow" and res["requested_color"] == "blue"
    assert res["applied"] is False
    assert "green" in res["actual"]
    assert "PIXY" in res["reason"]
    assert pixy.set_state("normal")["requested_color"] == "green"
    assert pixy.set_state("autonomous")["requested_color"] == "purple"
    assert pixy.set_state("error")["requested_color"] == "red"

    calls: list[str] = []
    ok_backend = LedController(backend=lambda color: (calls.append(color), True)[1], device_name="SIMU")
    r = ok_backend.set_state("follow")
    assert r["supported"] is True and r["applied"] is True and r["actual"] == "blue"
    assert calls[-1] == "blue"
    fail = LedController(backend=lambda color: False, device_name="SIMU")
    r2 = fail.set_state("error")
    assert r2["ok"] is False and r2["applied"] is False and r2["last_error"]


# -------------------------------------------------------------------- outils
class FakeSceneAnalyzer:
    def __init__(self, scenes):
        self.scenes = list(scenes)
        self.calls = 0

    def analyze_frame(self, frame, *, pan=None, tilt=None, prompt=""):
        idx = min(self.calls, len(self.scenes) - 1)
        self.calls += 1
        return self.scenes[idx]


def _scene(*objects: tuple[str, float, float, float]) -> SceneAnalysis:
    return SceneAnalysis(
        description="Scène simulée",
        objects=[
            SceneObject(name=name, description="aspect simulé", location="zone", cx=cx, cy=cy, confidence=conf)
            for name, cx, cy, conf in objects
        ],
    )


def _make_ctx(tmp_path, scenes, *, settings: AgentSettings | None = None, pointing=None, look_at_user=None):
    mem = VisualMemory(tmp_path / "vis.db")
    cam = CameraManager(UvcCameraController(), clock=lambda: 0.0)
    cfg = Settings(agent=settings or AgentSettings(max_tool_steps=4))
    ctx = AgentContext(
        frame_provider=lambda: _frame(60),
        scene_analyzer=FakeSceneAnalyzer(scenes),
        memory=mem,
        camera=cam,
        settings_provider=lambda: cfg,
        pointing_provider=(lambda: pointing) if pointing is not None else None,
        look_at_user=look_at_user,
        sleep=lambda s: None,
        motion_settle_s=0.0,
    )
    return ctx, build_tool_registry(ctx), mem, cam


def test_outils_inspection_deplacement_memoire_et_zoom(tmp_path):
    ctx, reg, mem, cam = _make_ctx(tmp_path, [_scene(("clavier", 0.8, 0.6, 0.9))])
    assert reg.execute("capture_image")["ok"] is True
    inspected = reg.execute("inspect_environment")
    assert inspected["ok"] is True
    assert inspected["scene"]["objects"][0]["name"] == "clavier"
    assert inspected["stored_to_disk"] is False
    assert mem.get("clavier") is not None

    moved = reg.execute("move_camera", {"direction": "left", "amount": 15})
    assert moved["ok"] is True
    assert cam.position.pan == pytest.approx(15.0)
    # Bornage des montants.
    reg.execute("move_camera", {"direction": "left", "amount": 500})
    assert cam.position.pan == pytest.approx(90.0)
    assert reg.execute("move_camera", {"direction": "diagonale"})["ok"] is False

    remembered = reg.execute(
        "remember_object",
        {"name": "Souris", "description": "blanche", "location": "bureau", "user_info": "sans fil"},
    )
    assert remembered["ok"] is True
    listing = reg.execute("get_visual_memory", {"query": "souris"})
    assert listing["objects"][0]["user_info"] == "sans fil"
    assert "pas une preuve actuelle" in listing["note"]

    zin = reg.execute("zoom_in", {"step": 1.5})
    assert zin["ok"] is True and cam.position.zoom == pytest.approx(2.5)
    zout = reg.execute("zoom_out", {"step": 50})
    assert zout["ok"] is True and cam.position.zoom == pytest.approx(1.0)
    pos = reg.execute("get_camera_position")
    assert pos["ok"] is True and pos["position"]["zoom"] == pytest.approx(1.0)
    assert pos["led"]["supported"] is False


def test_outils_look_at_object_et_reverification(tmp_path):
    scenes = [
        _scene(("clavier", 0.85, 0.5, 0.9)),   # vue initiale, décalé à droite
        _scene(("clavier", 0.5, 0.5, 0.9)),    # après déplacement : confirmé centré
    ]
    ctx, reg, mem, cam = _make_ctx(tmp_path, scenes)
    res = reg.execute("look_at_object", {"object_name": "clavier"})
    assert res["ok"] is True and res["found"] is True and res["verified"] is True
    assert res["moved"] is True
    assert cam.position.pan < 0.0  # visage/objet à droite → caméra tourne à droite
    saved = mem.get("clavier")
    assert saved is not None and saved.seen_count >= 2
    assert saved.missed_count == 0

    # Objet mémorisé mais absent de la nouvelle vue : honnêteté, pas de fausse confirmation.
    scenes2 = [_scene(("souris", 0.5, 0.5, 0.9)), _scene()]
    ctx2, reg2, mem2, _ = _make_ctx(tmp_path / "b", scenes2)
    mem2.remember("clavier", location="bureau", pan=10.0, tilt=0.0)
    ctx2.memory = mem2
    res2 = reg2.execute("look_at_object", {"object_name": "clavier"})
    assert res2["ok"] is True and res2["found"] is False and res2["verified"] is False
    assert mem2.get("clavier").missed_count == 1


def test_outils_recherche_bornee_et_honnete(tmp_path):
    cfg = AgentSettings(search_max_moves=2, search_timeout_s=100.0)
    # Toujours absent : la recherche ne prétend rien et s'arrête au budget.
    ctx, reg, mem, cam = _make_ctx(tmp_path, [_scene(("souris", 0.5, 0.5, 0.9))], settings=cfg)
    first = reg.execute("search_object", {"object_name": "clavier"})
    assert first["ok"] is True and first["found"] is False and first["search_finished"] is False
    assert first["moves_remaining"] == 2
    reg.execute("move_camera", {"direction": "left", "amount": 10})
    second = reg.execute("search_object", {"object_name": "clavier"})
    assert second["found"] is False and second["moves_used"] == 1
    reg.execute("move_camera", {"direction": "right", "amount": 10})
    third = reg.execute("search_object", {"object_name": "clavier"})
    assert third["ok"] is True and third["found"] is False and third["verified"] is False
    assert third["search_finished"] is True and third["reason"] == "limite_mouvements_atteinte"
    assert "confirmation visuelle" in third["message"]
    # Budget épuisé : move_camera refuse un mouvement supplémentaire de recherche.
    blocked = reg.execute("move_camera", {"direction": "left", "amount": 5})
    assert blocked["ok"] is False and blocked["error"] == "recherche_limite_mouvements"
    assert mem.get("clavier") is None or mem.get("clavier").missed_count >= 1

    # Recherche avec confirmation visuelle après déplacement vers la zone.
    scenes = [
        _scene(("souris", 0.5, 0.5, 0.9)),   # inspection initiale : clavier absent
        _scene(("clavier", 0.8, 0.5, 0.9)),  # après déplacement : visible mais décalé
        _scene(("clavier", 0.5, 0.5, 0.9)),  # après centrage : vérifié
    ]
    ctx2, reg2, mem2, _ = _make_ctx(tmp_path / "c", scenes)
    r0 = reg2.execute("search_object", {"object_name": "clavier"})
    assert r0["found"] is False
    reg2.execute("move_camera", {"direction": "left", "amount": 12})
    r1 = reg2.execute("search_object", {"object_name": "clavier"})
    assert r1["ok"] is True and r1["found"] is True and r1["verified"] is True
    assert r1["object"]["name"] == "clavier"

    # Délai dépassé : recherche conclue honnêtement sans confirmation.
    clock = [0.0]
    ctx3, reg3, _, _ = _make_ctx(tmp_path / "d", [_scene(("souris", 0.5, 0.5, 0.9))], settings=cfg)
    ctx3.clock = lambda: clock[0]
    r = reg3.execute("search_object", {"object_name": "clavier"})
    assert r["found"] is False and r["search_finished"] is False
    clock[0] = 500.0
    timeout = reg3.execute("search_object", {"object_name": "clavier"})
    assert timeout["found"] is False and timeout["search_finished"] is True
    assert timeout["reason"] == "delai_depasse"


def test_outils_pointage_et_regard_utilisateur(tmp_path):
    pointing = detect_pointing(_pointing_landmarks(), score=0.95, aspect=4.0 / 3.0)
    scenes = [_scene(("Souris", 0.80, 0.50, 0.9), ("Clavier", 0.80, 0.54, 0.9))]
    ctx, reg, _, _ = _make_ctx(tmp_path, scenes, pointing=pointing)
    res = reg.execute("get_pointed_object")
    assert res["ok"] is True and res["pointing_present"] is True
    assert res["ambiguous"] is True and res["ask_user_if_ambiguous"] is True
    assert len(res["candidates"]) == 2

    ctx_none, reg_none, _, _ = _make_ctx(tmp_path / "b", scenes, pointing=None)
    assert reg_none.execute("get_pointed_object")["pointing_present"] is False

    called = []
    ctx3, reg3, _, _ = _make_ctx(
        tmp_path / "c", scenes, look_at_user=lambda: (called.append(1), {"ok": True, "centered": True})[1]
    )
    assert reg3.execute("look_at_user")["centered"] is True and called


# --------------------------------------------------------------- boucle LLM
class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    async def __call__(self, messages, **kwargs):
        self.calls.append([dict(m) for m in messages])
        reply = self.replies.pop(0) if self.replies else "silence"
        return LLMReply(text=reply, provider="fake", model="fake-1", latency_ms=1.0)


def _agent(tmp_path, replies, *, settings: AgentSettings | None = None):
    ctx, reg, mem, cam = _make_ctx(tmp_path, [_scene(("clavier", 0.5, 0.5, 0.9))], settings=settings)
    cfg = Settings(agent=settings or AgentSettings(max_tool_steps=4))
    llm = FakeLLM(replies)
    agent = StanleyAgent(reg, llm, settings_provider=lambda: cfg, logger=logging.getLogger("test.agent"))
    return agent, llm, ctx, cam


def test_boucle_agent_outil_puis_reponse_et_parseur(tmp_path):
    say, tool, args = parse_agent_output('```json\n{"say":"je regarde","tool":"move_camera","args":{"direction":"left","amount":5}}\n```')
    assert (say, tool, args) == ("je regarde", "move_camera", {"direction": "left", "amount": 5})
    assert parse_agent_output("Bonjour naturel")[1] is None
    assert parse_agent_output('{"function": {"name": "zoom_in", "arguments": "{\\"step\\": 1}"}}')[1:3] == ("zoom_in", {"step": 1})

    agent, llm, ctx, cam = _agent(
        tmp_path,
        [
            '{"tool": "capture_image", "args": {}}',
            "Je vois très bien, il y a un clavier.",
        ],
    )
    result = asyncio.run(agent.run("Est-ce que tu vois quelque chose ?"))
    assert result.text == "Je vois très bien, il y a un clavier."
    assert result.steps == 2
    assert [c["name"] for c in result.tool_calls] == ["capture_image"]
    assert result.tool_calls[0]["ok"] is True
    # Le résultat de l'outil est renvoyé au LLM dans le message suivant.
    second_call_msgs = llm.calls[1]
    assert any("[Résultat outil capture_image]" in m["content"] for m in second_call_msgs)
    assert cam.position.pan == 0.0


def test_boucle_agent_limite_outil_inconnu_et_annulation(tmp_path):
    agent, _, ctx, _ = _agent(
        tmp_path,
        ['{"tool": "outil_inexistant", "args": {}}', "Tant pis pour cet outil."],
    )
    res = asyncio.run(agent.run("test"))
    assert res.tool_calls[0]["ok"] is False and res.tool_calls[0]["error"] == "outil_inconnu"
    assert res.text == "Tant pis pour cet outil."

    agent2, _, _, _ = _agent(
        tmp_path / "b",
        ['{"tool": "capture_image"}', '{"tool": "capture_image"}', '{"tool": "capture_image"}'],
        settings=AgentSettings(max_tool_steps=2),
    )
    res2 = asyncio.run(agent2.run("boucle"))
    assert res2.data.get("tool_limit_reached") is True
    assert len(res2.tool_calls) == 2

    agent3, llm3, ctx3, _ = _agent(tmp_path / "c", ["ne doit pas être appelé"])
    ctx3.cancel_event.set()
    res3 = asyncio.run(agent3.run("urgence"))
    assert res3.interrupted is True and not llm3.calls

    agent4, llm4, _, _ = _agent(tmp_path / "d", ["réponse simple"], settings=AgentSettings(enabled=False))
    res4 = asyncio.run(agent4.run("salut"))
    assert res4.text == "réponse simple" and res4.tool_calls == []


def test_assistant_utilise_boucle_agent(tmp_path):
    agent, _, _, cam = _agent(tmp_path, ['{"tool": "move_camera", "args": {"direction": "left", "amount": 8}}', "C'est fait."])
    bus = EventBus()
    store = MemoryStore(tmp_path / "s.db")
    assistant = Assistant(store, bus, MenuController(bus), logger=logging.getLogger("test"), agent=agent)
    reply = asyncio.run(assistant.handle_text("Tu peux regarder à gauche ?"))
    assert reply.text == "C'est fait."
    assert reply.source == "llm" and reply.action == "agent"
    assert reply.data["tool_calls"][0]["name"] == "move_camera"
    assert cam.position.pan == pytest.approx(8.0)
    # Les échanges restent mémorisés dans l'historique texte.
    assert store.count_messages() >= 2


def test_agent_bloque_fuite_resultat_outil(tmp_path):
    agent, llm, _, _ = _agent(
        tmp_path / "leak1",
        ['[Résultat outil get_scene_objects] {"objects": []}', "Aucun objet trouvé."],
    )
    res = asyncio.run(agent.run("supprime ça"))
    assert res.text == "Aucun objet trouvé."
    assert len(llm.calls) == 2

    agent2, _, _, _ = _agent(
        tmp_path / "leak2",
        [
            '[Résultat outil get_scene_objects] {"objects": []}',
            '[Résultat outil get_scene_objects] {"objects": []}',
        ],
    )
    res2 = asyncio.run(agent2.run("supprime ça"))
    assert "Résultat outil" not in res2.text
    assert res2.data.get("leaked_tool_result") is True


def test_compact_tool_result_reduit_scene_volumineuse():
    import json
    from stanley.agent.loop import _compact_tool_result

    big_objects = [
        {"id": i, "name": f"obj_{i}", "kind": "box", "parent_id": None if i < 5 else 1, "position": [i, 0, 0], "template": "maison"}
        for i in range(350)
    ]
    big_result = {
        "ok": True,
        "group": {"id": 1, "name": "MonVillage"},
        "children": [{"id": i, "name": f"c_{i}"} for i in range(300)],
        "state": {"scene": "demo", "mode": "lab", "selected_id": 1, "objects": big_objects, "lights": [{"id": 1}]},
    }
    raw = _compact_tool_result("create_procedural_model", big_result)
    assert len(raw) < 1500
    parsed = json.loads(raw)
    assert parsed["ok"] is True
    assert parsed["group"] == {"id": 1, "name": "MonVillage"}
    assert parsed["state"]["object_count"] == 350
    assert parsed["state"]["light_count"] == 1
    assert parsed["children_count"] == 300
    assert "children" not in parsed
