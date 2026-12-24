"""Tests curiosité, remarques spontanées et exploration pilotée par le LLM."""

from __future__ import annotations

import asyncio
import json
import logging

import numpy as np

from stanley.agent.proactive import ProactiveController
from stanley.brain.assistant import LLMReply
from stanley.bus import EventBus
from stanley.config import AgentSettings, Settings
from stanley.memory.visual import VisualMemory
from stanley.vision.camera_manager import CameraManager, Priority
from stanley.vision.camera_ptz import UvcCameraController
from stanley.vision.led import LedController
from stanley.vision.scene import SceneAnalysis, SceneObject


def _frame(value: int = 50) -> np.ndarray:
    return np.full((48, 64, 3), value, dtype=np.uint8)


class FakeAnalyzer:
    def __init__(self, scenes):
        self.scenes = list(scenes)
        self.calls = 0

    def analyze_frame(self, frame, *, pan=None, tilt=None, prompt=""):
        idx = min(self.calls, len(self.scenes) - 1)
        self.calls += 1
        return self.scenes[idx]


class FakeLLM:
    """Répond selon le type de prompt (exploration JSON vs remarque texte)."""

    def __init__(self, exploration=None, speech=None):
        self.exploration = list(exploration or [])
        self.speech = list(speech or [])
        self.calls: list[list[dict]] = []

    async def __call__(self, messages, **kwargs):
        self.calls.append(messages)
        system = str(messages[0].get("content", "")) if messages else ""
        if "explores la pièce" in system or "exploration" in system.lower():
            text = self.exploration.pop(0) if self.exploration else '{"action": "stay", "reason": "rien"}'
        else:
            text = self.speech.pop(0) if self.speech else "SILENCE"
        if not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False)
        return LLMReply(text=text, provider="fake", model="fake-1", latency_ms=1.0)


def _scene_objs(desc: str, *objs: SceneObject) -> SceneAnalysis:
    return SceneAnalysis(description=desc, objects=list(objs))


def _controller(
    tmp_path,
    *,
    scenes,
    llm,
    settings: AgentSettings,
    clock,
    spoken=None,
    led=None,
    cam=None,
):
    bus = EventBus()
    memory = VisualMemory(tmp_path / "vis.db")
    cam = cam or CameraManager(UvcCameraController(), clock=lambda: clock[0])
    led = led or LedController(backend=lambda color: True, device_name="SIMU")
    spoken = spoken if spoken is not None else []
    controller = ProactiveController(
        bus=bus,
        settings_provider=lambda: Settings(agent=settings),
        memory=memory,
        scene_analyzer=FakeAnalyzer(scenes),
        camera=cam,
        frame_provider=lambda: _frame(),
        llm_chat=llm,
        speak_callback=lambda text: spoken.append(text),
        logger_=logging.getLogger("test.proactive"),
        clock=lambda: clock[0],
        led=led,
    )
    return controller, bus, memory, cam, led, spoken


def _events(bus: EventBus, etype: str):
    return [e for e in bus.recent(100) if e.get("type") == etype]


# ------------------------------------------------------- curiosité / remarques
def test_curiosite_remarque_spontanee_sans_repetition(tmp_path):
    clock = [0.0]
    llm = FakeLLM(speech=["Tiens, un clavier mécanique !", "Une lampe allumée, jolie ambiance."])
    settings = AgentSettings(
        exploration_enabled=False,
        observation_enabled=True,
        spontaneous_enabled=True,
        spontaneous_cooldown_s=100.0,
        spontaneous_object_cooldown_s=600.0,
        observation_interval_s=1.0,
    )
    scenes = [
        _scene_objs(
            "Un clavier sur le bureau",
            SceneObject("clavier", "noir rétroéclairé", "bureau", 0.6, 0.5, 0.9, True),
        ),
        _scene_objs(
            "Un clavier et une lampe",
            SceneObject("clavier", "noir rétroéclairé", "bureau", 0.6, 0.5, 0.9, True),
            SceneObject("lampe", "chaude", "coin", 0.2, 0.4, 0.9, True),
        ),
        _scene_objs(
            "Une lampe allumée",
            SceneObject("lampe", "chaude", "coin", 0.2, 0.4, 0.9, True),
        ),
    ]
    ctrl, bus, memory, cam, led, spoken = _controller(
        tmp_path, scenes=scenes, llm=llm, settings=settings, clock=clock
    )
    res = asyncio.run(ctrl.run_once(now=0.0, force=True))
    assert res is not None and res["observed"] is True
    events = _events(bus, "proactive_speech")
    assert len(events) == 1
    assert events[0]["object"] == "clavier"
    assert "clavier" in events[0]["text"].lower()
    assert spoken == ["Tiens, un clavier mécanique !"]
    assert memory.get("clavier") is not None

    # Cooldown global : même avec un nouvel objet intéressant, silence.
    asyncio.run(ctrl.run_once(now=10.0, force=True))
    assert len(_events(bus, "proactive_speech")) == 1

    # Après cooldown global et cooldown objet, la nouvelle lampe peut être commentée.
    asyncio.run(ctrl.run_once(now=200.0, force=True))
    events = _events(bus, "proactive_speech")
    assert len(events) == 2
    assert events[1]["object"] == "lampe"
    assert spoken[-1].startswith("Une lampe")

    # Le clavier déjà commenté n'est pas re-commenté même avec cooldown global écoulé.
    clock[0] = 1000.0
    asyncio.run(ctrl.run_once(now=1000.0, force=True))
    assert all(e["object"] != "clavier" for e in _events(bus, "proactive_speech")[1:])


def test_remarque_respecte_silence_et_pause_conversation(tmp_path):
    clock = [0.0]
    llm = FakeLLM(speech=["SILENCE", "Un clavier ? Intéressant."])
    settings = AgentSettings(
        exploration_enabled=False,
        observation_enabled=True,
        spontaneous_enabled=True,
        spontaneous_cooldown_s=0.0,
        spontaneous_object_cooldown_s=0.0,
        observation_interval_s=1.0,
        exploration_idle_s=25.0,
        change_threshold=0.0,
    )
    scene = _scene_objs(
        "Bureau",
        SceneObject("clavier", "noir", "bureau", 0.5, 0.5, 0.9, True),
    )
    ctrl, bus, _, _, _, spoken = _controller(
        tmp_path, scenes=[scene], llm=llm, settings=settings, clock=clock
    )
    # Le LLM choisit SILENCE : aucune publication, aucun discours.
    asyncio.run(ctrl.run_once(now=0.0, force=True))
    assert _events(bus, "proactive_speech") == []
    assert spoken == []

    # Pendant une conversation : activité → pause, aucun cycle spontané.
    ctrl.note_activity()
    assert asyncio.run(ctrl.run_once(now=0.5)) is None
    # Fin de pause mais pas encore assez d'inactivité (25 s).
    assert asyncio.run(ctrl.run_once(now=5.0)) is None
    # Assez d'inactivité : observation et remarque autorisées.
    res = asyncio.run(ctrl.run_once(now=40.0))
    assert res is not None and res["observed"] is True
    assert spoken == ["Un clavier ? Intéressant."]
    assert len(_events(bus, "proactive_speech")) == 1


def test_remarques_desactivees_ou_urgence_coupent_tout(tmp_path):
    clock = [0.0]
    llm = FakeLLM(speech=["Ne doit pas parler"], exploration=['{"action": "left", "amount": 20}'])
    settings = AgentSettings(
        spontaneous_enabled=False,
        exploration_enabled=True,
        observation_enabled=True,
        exploration_idle_s=0.0,
        spontaneous_cooldown_s=0.0,
    )
    scene = _scene_objs(
        "Bureau",
        SceneObject("clavier", "noir", "bureau", 0.5, 0.5, 0.9, True),
    )
    ctrl, bus, _, cam, led, spoken = _controller(
        tmp_path, scenes=[scene], llm=llm, settings=settings, clock=clock
    )
    asyncio.run(ctrl.run_once(now=0.0, force=True))
    assert _events(bus, "proactive_speech") == []
    assert spoken == []
    assert _events(bus, "proactive_observation")  # observation et exploration continuent

    # Arrêt d'urgence : ni observation, ni mouvement, ni parole.
    cam.emergency_stop("test")
    led.set_state("error")
    before_pan = cam.position.pan
    calls_before = len(llm.calls)
    assert asyncio.run(ctrl.run_once(now=50.0, force=True)) is None
    assert cam.position.pan == before_pan
    assert len(llm.calls) == calls_before
    # La LED reste rouge, pas écrasée par un cycle normal.
    assert led.get_status()["requested_color"] == "red"


# --------------------------------------------------------------- exploration
def test_exploration_decidee_par_llm_evite_zones_et_se_repose(tmp_path):
    clock = [0.0]
    llm = FakeLLM(
        exploration=[
            {"action": "left", "amount": 20, "reason": "voir le bureau à gauche"},
            {"action": "up", "amount": 10, "reason": "vérifier l'étagère"},
            {"action": "stop", "reason": "rien d'intéressant"},
        ]
    )
    settings = AgentSettings(
        exploration_enabled=True,
        observation_enabled=True,
        spontaneous_enabled=False,
        exploration_idle_s=0.0,
        exploration_dwell_s=0.0,
        observation_interval_s=1.0,
        exploration_max_steps=3,
        exploration_rest_s=10.0,
    )
    scene = _scene_objs("Un bureau vide", SceneObject("bureau", "", "centre", 0.5, 0.5, 0.9, False))
    ctrl, bus, _, cam, led, _ = _controller(
        tmp_path, scenes=[scene], llm=llm, settings=settings, clock=clock
    )

    res1 = asyncio.run(ctrl.run_once(now=0.0, force=True))
    assert res1 is not None and res1["moved"] is True
    decisions = _events(bus, "proactive_decision")
    assert decisions[-1]["action"] == "left" and decisions[-1]["moved"] is True
    assert decisions[-1]["reason"] == "voir le bureau à gauche"
    # Décision du LLM respectée : gauche = pan positif (et non l'ancien balayage fixe -60).
    assert cam.position.pan == 20.0
    # La LED reflète l'exploration autonome.
    assert led.get_status()["requested_color"] == "purple"

    res2 = asyncio.run(ctrl.run_once(now=2.0, force=True))
    assert res2 is not None and res2["moved"] is True
    assert cam.position.tilt == 10.0
    # Le 2e appel LLM a bien reçu la zone déjà visitée dans son contexte.
    second_prompt = llm.calls[-1][-1]["content"]
    assert "visited_zones_recent" in second_prompt and "0:0" in second_prompt

    # Revenir dans une zone récemment inspectée est refusé.
    llm.exploration.insert(0, {"action": "down", "amount": 10, "reason": "revenir au centre"})
    res3 = asyncio.run(ctrl.run_once(now=4.0, force=True))
    assert res3 is not None and res3["moved"] is False
    assert _events(bus, "proactive_decision")[-1]["reason"] == "zone_deja_inspectee_recemment"
    assert cam.position.pan == 20.0

    # Stop décidé par le LLM : repos, plus de mouvement, LED revient au vert normal.
    res4 = asyncio.run(ctrl.run_once(now=6.0, force=True))
    assert res4 is not None and res4["moved"] is False
    assert ctrl.get_status()["resting"] is True
    assert led.get_status()["requested_color"] == "green"
    # Pendant le repos, aucun nouvel appel LLM d'exploration.
    calls_after_stop = len(llm.calls)
    asyncio.run(ctrl.run_once(now=8.0, force=True))
    assert len(llm.calls) == calls_after_stop
    # Après le repos, l'exploration peut reprendre (nouvelle décision).
    llm.exploration.append({"action": "down", "amount": 20, "reason": "reprendre"})
    clock[0] = 30.0
    res5 = asyncio.run(ctrl.run_once(now=30.0, force=True))
    assert res5 is not None and res5["moved"] is True
    assert ctrl.get_status()["resting"] is False


def test_exploration_budget_et_suspension_suivi_et_manuel(tmp_path):
    clock = [0.0]
    llm = FakeLLM(
        exploration=[
            {"action": "left", "amount": 20},
            {"action": "left", "amount": 20},
            {"action": "left", "amount": 20},
            {"action": "left", "amount": 20},
        ]
    )
    settings = AgentSettings(
        exploration_enabled=True,
        observation_enabled=True,
        spontaneous_enabled=False,
        exploration_idle_s=0.0,
        exploration_dwell_s=0.0,
        exploration_interval_s=0.0,
        exploration_max_steps=2,
        exploration_rest_s=50.0,
    )
    scene = _scene_objs("Pièce", SceneObject("chaise", "", "centre", 0.5, 0.5, 0.9, False))
    ctrl, bus, _, cam, led, _ = _controller(
        tmp_path, scenes=[scene], llm=llm, settings=settings, clock=clock
    )

    # Mode suivi actif : exploration suspendue et LED bleue.
    cam.set_mode("follow")
    assert asyncio.run(ctrl.run_once(now=0.0, force=True)) is None
    assert cam.position.pan == 0.0
    assert led.get_status()["requested_color"] == "blue"
    cam.set_mode("off")

    # Deux mouvements autorisés puis budget atteint → repos.
    assert asyncio.run(ctrl.run_once(now=1.0, force=True))["moved"] is True
    assert asyncio.run(ctrl.run_once(now=2.0, force=True))["moved"] is True
    assert cam.position.pan == 40.0
    res_budget = asyncio.run(ctrl.run_once(now=3.0, force=True))
    assert res_budget is not None and res_budget["moved"] is False
    decisions = _events(bus, "proactive_decision")
    assert decisions[-1]["action"] == "rest" and decisions[-1]["reason"] == "budget_exploration_atteint"
    assert ctrl.get_status()["resting"] is True

    # Reprise après repos puis préemption manuelle : le bail manuel gagne.
    clock[0] = 100.0
    cam.move_manual(pan=-5.0)
    denied = cam.move(owner="proactive:explore", priority=Priority.EXPLORATION, pan=10.0)
    assert denied["ok"] is False
    ctrl.note_manual_move()
    status = ctrl.get_status()
    assert status["followup_pending"] is True
    assert status["paused"] is True


def test_suivi_manuel_declenche_observation_et_commentaire(tmp_path):
    clock = [0.0]
    llm = FakeLLM(speech=["Ah, tu me montres ton clavier ? Sympa."])
    settings = AgentSettings(
        exploration_enabled=False,
        observation_enabled=True,
        spontaneous_enabled=True,
        spontaneous_cooldown_s=0.0,
        spontaneous_object_cooldown_s=0.0,
        exploration_idle_s=200.0,
        manual_hold_s=0.5,
        observation_interval_s=1.0,
    )
    scene = _scene_objs(
        "Clavier tout proche",
        SceneObject("clavier", "noir", "bureau", 0.5, 0.5, 0.9, False),
    )
    ctrl, bus, memory, cam, led, spoken = _controller(
        tmp_path, scenes=[scene], llm=llm, settings=settings, clock=clock
    )
    # Objet déjà connu et déjà commenté : normalement pas de nouvelle remarque.
    memory.remember("clavier", description="noir", confidence=0.9)
    ctrl._remarked["clavier"] = -1000.0  # noqa: SLF001 - scénario de test

    # L'utilisateur manipule la caméra manuellement.
    ctrl.note_manual_move()
    assert asyncio.run(ctrl.run_once(now=0.25)) is None  # bail manuel encore actif
    res = asyncio.run(ctrl.run_once(now=1.0))             # suivi après le bail manuel
    assert res is not None and res["manual_followup"] is True
    assert spoken == ["Ah, tu me montres ton clavier ? Sympa."]
    events = _events(bus, "proactive_speech")
    assert events and events[0]["object"] == "clavier"
    assert ctrl.get_status()["followup_pending"] is False
    # L'observation a mis à jour la date de dernière observation en mémoire.
    assert memory.get("clavier").seen_count >= 2
