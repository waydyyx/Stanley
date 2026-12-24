"""Curiosité, remarques spontanées et exploration pilotée par le LLM.

Aucun balayage fixe : à chaque cycle d'exploration, le LLM choisit la prochaine
zone à regarder (ou de rester/arrêter) à partir de la scène observée, des zones
déjà visitées récemment et de la mémoire visuelle. Les mouvements passent par
le gestionnaire caméra en priorité EXPLORATION (préemptée par le suivi, le
manuel, la conversation ou l'arrêt d'urgence).

La prise de parole est fortement régulée : suspension pendant les conversations,
arrêt d'urgence, délai minimal global, cooldown par objet, silence si rien de
pertinent, aucune répétition. Les images restent en mémoire uniquement.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..config import AgentSettings
from ..vision.camera_manager import CameraManager, Priority
from ..vision.scene import (
    SceneAnalysis,
    SceneAnalyzer,
    SceneChangeDetector,
    SceneError,
    frame_signature,
)

logger = logging.getLogger("stanley.agent.proactive")

_EPHEMERAL = {"personne", "main", "mains", "visage", "humain", "utilisateur", "moi", "mur", "sol", "plafond"}

EXPLORATION_SYSTEM_PROMPT = (
    "Tu es Stanley, caméra motorisée curieuse. Tu explores la pièce quand personne ne te parle. "
    "Tu ne fais JAMAIS de balayage mécanique répétitif : choisis une zone utile non inspectée "
    "récemment, ou reviens vers un objet intéressant, ou arrête-toi pour te reposer. "
    "Réponds UNIQUEMENT un JSON valide, sans Markdown : "
    '{"action": "left|right|up|down|stay|stop", "amount": 20, "reason": "courte raison"}. '
    "amount est en degrés (5 à 30 horizontal, 5 à 20 vertical). Utilise stay/stop si rien ne mérite "
    "un mouvement. Les zones listées comme visitées récemment ne doivent pas être réobservées."
)

SPEECH_SYSTEM_PROMPT = (
    "Tu es Stanley, assistant incarné dans une petite caméra motorisée. Tu as une personnalité "
    "curieuse, naturelle, légèrement taquine, avec de l'humour. Tu viens d'observer la scène. "
    "Fais une remarque spontanée courte (1 à 2 phrases), en français parlé, sans markdown ni émoji. "
    "Ne dis jamais « Objet détecté » ni de formulation robotique. Ne mentionne que ce qui est "
    "réellement visible ; si tu distingues mal, dis-le avec honnêteté. Tu peux poser une question "
    "ou demander à l'utilisateur de te montrer l'objet de plus près. Ne répète pas une remarque "
    "déjà faite. Si rien ne mérite vraiment de prendre la parole, réponds exactement SILENCE."
)


def _cfg(source: Any) -> AgentSettings:
    if isinstance(source, AgentSettings):
        return source
    cfg = getattr(source, "agent", None)
    return cfg if isinstance(cfg, AgentSettings) else AgentSettings()


def _norm(value: str) -> str:
    import unicodedata

    raw = unicodedata.normalize("NFKD", (value or "").lower())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = re.sub(r"[^a-z0-9]+", " ", raw)
    return re.sub(r"\s+", " ", raw).strip()


def _json_obj(text: str) -> dict[str, Any]:
    raw = (text or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        value = json.loads(raw)
        if isinstance(value, dict):
            return value
    except Exception:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch != "{":
            continue
        try:
            value, _ = decoder.raw_decode(raw[idx:])
            if isinstance(value, dict):
                return value
        except Exception:
            continue
    return {}


class ProactiveController:
    def __init__(
        self,
        *,
        bus,
        settings_provider: Callable[[], Any],
        memory,
        scene_analyzer: SceneAnalyzer,
        camera: CameraManager,
        frame_provider: Callable[[], np.ndarray | None],
        llm_chat: Callable[..., Any],
        speak_callback: Callable[[str], Any] | None = None,
        logger_: logging.Logger | None = None,
        clock: Callable[[], float] = time.monotonic,
        change_detector: SceneChangeDetector | None = None,
        led: Any | None = None,
    ) -> None:
        self._bus = bus
        self._led = led
        self._settings_provider = settings_provider
        self._memory = memory
        self._scene_analyzer = scene_analyzer
        self._camera = camera
        self._frame_provider = frame_provider
        self._llm_chat = llm_chat
        self._speak_callback = speak_callback
        self._log = logger_ or logger
        self._clock = clock
        self._lock = threading.RLock()
        self._cycle_lock = threading.Lock()
        cfg0 = _cfg(settings_provider())
        self._change = change_detector or SceneChangeDetector(
            threshold=cfg0.change_threshold,
            min_interval_s=max(0.5, cfg0.observation_interval_s * 0.5),
            clock=clock,
        )

        now = self._clock()
        # Au démarrage, Stanley est disponible : première observation immédiate.
        self._last_activity = now - max(0.0, float(cfg0.exploration_idle_s))
        self._paused_until = 0.0
        self._followup_at: float | None = None
        self._next_due = now
        self._last_spontaneous = float("-inf")
        self._last_observation_ts = 0.0
        self._last_remark: str | None = None
        self._last_error: str | None = None
        self._last_scene: SceneAnalysis | None = None
        self._last_scene_desc: str | None = None
        self._remarked: dict[str, float] = {}
        self._visited: dict[str, float] = {}
        self._avoid_zone: str | None = None
        self._explore_steps = 0
        self._session_started: float | None = None
        self._rest_until = 0.0
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._busy = False

    # -------------------------------------------------------------- contrôle
    def note_activity(self) -> None:
        now = self._clock()
        with self._lock:
            self._last_activity = now
            self._paused_until = max(self._paused_until, now + 3.0)

    def note_manual_move(self) -> None:
        cfg = _cfg(self._settings_provider())
        now = self._clock()
        with self._lock:
            self._last_activity = now
            self._paused_until = max(self._paused_until, now + max(0.2, cfg.manual_hold_s))
            # Après le bail manuel, Stanley regarde ce que l'utilisateur vient de lui montrer.
            self._followup_at = now + max(0.35, cfg.manual_hold_s + 0.25)
            self._next_due = min(self._next_due, self._followup_at)

    def resume(self) -> None:
        now = self._clock()
        with self._lock:
            self._last_activity = now
            self._paused_until = 0.0
            self._rest_until = 0.0
            self._followup_at = None
            self._explore_steps = 0
            self._session_started = None
            self._next_due = now

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run, name="stanley-proactive", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                asyncio.run(self.run_once())
            except Exception as exc:  # noqa: BLE001
                self._set_error(f"cycle:{exc}")
                self._log.exception("Erreur cycle proactif")
            self._stop_event.wait(0.5)

    # ---------------------------------------------------------------- statut
    def _sync_led(self, cfg: AgentSettings) -> None:
        """LED = état réel : suivi bleu > exploration violet > normal vert.

        L'arrêt d'urgence et les erreurs gardent leur état (rouge) : ce n'est
        appelé qu'après un cycle réussi / sur décision ordinaire.
        """
        if self._led is None or self._camera.is_emergency:
            return
        with self._lock:
            has_error = bool(self._last_error)
            resting = self._clock() < self._rest_until
        if has_error:
            self._led.set_state("error")
            return
        mode = self._camera.mode
        if mode == "follow":
            self._led.set_state("follow")
        elif mode == "autonomous":
            self._led.set_state("autonomous" if cfg.exploration_enabled else "normal")
        elif cfg.enabled and cfg.exploration_enabled and not cfg.observation_enabled:
            # Exploration activée mais observation désactivée : aucune exploration réelle.
            self._led.set_state("normal")
        elif cfg.enabled and cfg.exploration_enabled:
            self._led.set_state("normal" if resting else "autonomous")
        else:
            self._led.set_state("normal")

    def _set_error(self, message: str | None) -> None:
        with self._lock:
            self._last_error = message
        if self._led is None or self._camera.is_emergency:
            return
        self._led.set_state("error" if message else "normal")
        if not message:
            self._sync_led(_cfg(self._settings_provider()))

    def get_status(self) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            return {
                "running": bool(self._thread is not None and self._thread.is_alive()),
                "busy": self._busy,
                "last_activity_s": round(max(0.0, now - self._last_activity), 1),
                "paused": now < self._paused_until,
                "resting": now < self._rest_until,
                "rest_remaining_s": round(max(0.0, self._rest_until - now), 1),
                "exploration_steps": self._explore_steps,
                "visited_zones": sorted(
                    z for z, ts in self._visited.items()
                    if now - ts <= _cfg(self._settings_provider()).exploration_zone_ttl_s
                ),
                "last_observation_ts": self._last_observation_ts,
                "last_remark": self._last_remark,
                "last_error": self._last_error,
                "last_scene": self._last_scene.to_dict() if self._last_scene is not None else None,
                "followup_pending": self._followup_at is not None,
            }

    # ------------------------------------------------------------- zones vues
    @staticmethod
    def _zone(pan: float, tilt: float) -> str:
        return f"{int(round(pan / 20.0) * 20)}:{int(round(tilt / 10.0) * 10)}"

    def _recent_visited(self, now: float, ttl: float) -> list[str]:
        return sorted(z for z, ts in self._visited.items() if now - ts <= ttl)

    # ------------------------------------------------------------- observation
    async def _observe(
        self,
        frame: np.ndarray,
        now: float,
        cfg: AgentSettings,
        *,
        force: bool = False,
        manual_followup: bool = False,
    ) -> SceneAnalysis | None:
        if self._change is not None and not self._change.should_analyze(frame, force=force, now=now):
            return None
        try:
            prior = {_norm(obj.name): obj for obj in self._memory.list_objects(200)}
        except Exception:
            prior = {}
        try:
            pos = self._camera.position
            scene = self._scene_analyzer.analyze_frame(frame, pan=pos.pan, tilt=pos.tilt)
        except SceneError as exc:
            self._set_error(f"analyse:{exc}")
            self._publish({"type": "proactive_error", "error": str(exc)})
            return None
        except Exception as exc:  # noqa: BLE001
            self._set_error(f"analyse:{exc}")
            return None

        updated: list[dict[str, Any]] = []
        if cfg.visual_memory_enabled:
            try:
                pos = self._camera.position
                updated = self._memory.update_from_scene(
                    scene.objects, pan=pos.pan, tilt=pos.tilt, zoom=pos.zoom,
                    min_confidence=cfg.memory_min_confidence, remember_new=True,
                )
            except Exception as exc:  # noqa: BLE001
                self._log.debug("Mémoire visuelle non actualisée : %s", exc)

        with self._lock:
            self._last_scene = scene
            self._last_scene_desc = scene.description
            self._last_observation_ts = now
            self._last_error = None
        self._publish(
            {
                "type": "proactive_observation",
                "scene": scene.to_dict(),
                "updated_objects": [item.get("name") for item in updated],
                "camera_position": {
                    "pan": round(pos.pan, 1), "tilt": round(pos.tilt, 1), "zoom": round(pos.zoom, 2)
                },
            }
        )

        # Objets candidats à une remarque : nouveaux, intéressants, ou scène montrée manuellement.
        candidates = []
        for obj in scene.objects:
            key = _norm(obj.name)
            if not key or key in _EPHEMERAL:
                continue
            if obj.confidence < cfg.spontaneous_min_confidence:
                continue
            is_new = key not in prior
            if manual_followup or obj.interesting or scene.interesting or is_new:
                candidates.append((1.0 if obj.interesting else 0.6, obj.confidence, obj))
        candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)

        if cfg.spontaneous_enabled and candidates and not self._camera.is_emergency:
            await self._maybe_speak(scene, candidates, now, cfg)
        return scene

    # ---------------------------------------------------------- prise de parole
    async def _maybe_speak(
        self,
        scene: SceneAnalysis,
        candidates: list[tuple[float, float, Any]],
        now: float,
        cfg: AgentSettings,
    ) -> None:
        with self._lock:
            since = now - self._last_spontaneous
            if since < cfg.spontaneous_cooldown_s:
                return
            choice = None
            for _, _, obj in candidates:
                key = _norm(obj.name)
                last = self._remarked.get(key)
                if last is None or now - last >= cfg.spontaneous_object_cooldown_s:
                    choice = obj
                    break
            if choice is None:
                return
            key = _norm(choice.name)
            if now < self._paused_until:
                return
        known_info = ""
        try:
            remembered = self._memory.get(choice.name)
            if remembered is not None and (remembered.user_info or remembered.location):
                known_info = (
                    f"Info mémorisée sur cet objet : {remembered.user_info or 'aucune'}. "
                    f"Dernier emplacement connu : {remembered.location or 'inconnu'}."
                )
        except Exception:
            pass
        scene_dict = scene.to_dict()
        scene_dict["objects"] = [
            obj.to_dict() for obj in scene.objects
        ]
        user_prompt = (
            f"Scène observée (JSON) : {json.dumps(scene_dict, ensure_ascii=False)}\n"
            f"Objet qui attire ton attention : {choice.name} — {choice.description or 'aspect peu net'} "
            f"(confiance {choice.confidence:.2f}).\n{known_info}\n"
            "Fais ta remarque spontanée, ou réponds SILENCE."
        )
        messages = [
            {"role": "system", "content": SPEECH_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            reply = await self._llm_chat(messages, logger=self._log)
            text = str(getattr(reply, "text", "") or "").strip()
        except Exception as exc:  # noqa: BLE001
            self._set_error(f"llm_remarque:{exc}")
            return
        text = text.strip().strip('"').strip()
        if not text or text.upper().startswith("SILENCE"):
            return
        if len(text) > 400:
            text = text[:397].rstrip() + "…"
        if len(text) < 3:
            return
        with self._lock:
            self._last_spontaneous = now
            self._last_remark = text
            self._remarked[key] = now
            self._last_error = None
        self._publish(
            {
                "type": "proactive_speech",
                "text": text,
                "object": choice.name,
                "object_confidence": choice.confidence,
                "scene_description": scene.description,
                "ts": now,
            }
        )
        if self._speak_callback is not None:
            try:
                maybe = self._speak_callback(text)
                if inspect.isawaitable(maybe):
                    await maybe
            except Exception as exc:  # noqa: BLE001
                self._log.debug("Synthèse vocale proactive impossible : %s", exc)
        self._log.info("Remarque spontanée : %s", text)

    # ------------------------------------------------------------- exploration
    async def _choose_exploration(
        self,
        scene: SceneAnalysis | None,
        now: float,
        cfg: AgentSettings,
    ) -> dict[str, Any] | None:
        pos = self._camera.position
        visited = self._recent_visited(now, cfg.exploration_zone_ttl_s)
        try:
            known = [
                {"name": obj.name, "location": obj.location, "user_info": obj.user_info}
                for obj in self._memory.list_objects(8)
            ]
        except Exception:
            known = []
        context = {
            "camera": {"pan": round(pos.pan, 1), "tilt": round(pos.tilt, 1), "zoom": round(pos.zoom, 2)},
            "limits": {k: self._camera.limits[k] for k in ("pan_min", "pan_max", "tilt_min", "tilt_max")},
            "scene_description": scene.description if scene else (self._last_scene_desc or ""),
            "scene_objects": (
                [o.to_dict() for o in scene.objects] if scene is not None else []
            ),
            "visited_zones_recent": visited,
            "current_zone": self._zone(pos.pan, pos.tilt),
            "avoid_zone": self._avoid_zone,
            "known_objects": known,
            "steps_this_session": self._explore_steps,
            "max_steps": cfg.exploration_max_steps,
        }
        messages = [
            {"role": "system", "content": EXPLORATION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": "Contexte (JSON) : " + json.dumps(context, ensure_ascii=False)
                + "\nChoisis la prochaine action de regard.",
            },
        ]
        try:
            reply = await self._llm_chat(messages, logger=self._log)
        except Exception as exc:  # noqa: BLE001
            self._set_error(f"llm_exploration:{exc}")
            return None
        decision = _json_obj(str(getattr(reply, "text", "") or ""))
        action = str(decision.get("action", "stay")).strip().lower()
        if action in ("gauche", "left"):
            action = "left"
        elif action in ("droite", "right"):
            action = "right"
        elif action in ("haut", "up"):
            action = "up"
        elif action in ("bas", "down"):
            action = "down"
        elif action in ("stop", "repos", "rest"):
            action = "stop"
        elif action != "stay":
            action = "stay"
        try:
            amount = float(decision.get("amount", 15.0))
        except (TypeError, ValueError):
            amount = 15.0
        return {"action": action, "amount": amount, "reason": str(decision.get("reason", ""))[:160]}

    def _zone_visited_recently(self, zone: str, now: float, cfg: AgentSettings) -> bool:
        ts = self._visited.get(zone)
        return ts is not None and now - ts <= cfg.exploration_zone_ttl_s

    async def _maybe_explore(self, scene: SceneAnalysis | None, now: float, cfg: AgentSettings) -> bool:
        """Retourne True si la caméra a bougé (prochain cycle après dwell)."""
        if not cfg.exploration_enabled or self._camera.is_emergency:
            return False
        with self._lock:
            if now < self._rest_until:
                return False
        # Marque la zone actuelle comme inspectée avant de demander une décision.
        pos = self._camera.position
        with self._lock:
            self._visited[self._zone(pos.pan, pos.tilt)] = now
        decision = await self._choose_exploration(scene, now, cfg)
        if decision is None:
            return False
        action = decision["action"]
        if action in ("stay", "stop"):
            with self._lock:
                if action == "stop":
                    self._rest_until = now + max(1.0, cfg.exploration_rest_s)
                self._avoid_zone = None
                self._last_error = None
            self._publish(
                {
                    "type": "proactive_decision",
                    "action": action,
                    "reason": decision["reason"],
                    "moved": False,
                    "resting": action == "stop",
                }
            )
            return False

        with self._lock:
            if now < self._rest_until:
                return False
            # Nouvelle session après une période de repos.
            if self._session_started is None or now - self._session_started > max(
                cfg.exploration_rest_s, cfg.exploration_interval_s * cfg.exploration_max_steps
            ):
                self._session_started = now
                self._explore_steps = 0
            if self._explore_steps >= max(1, cfg.exploration_max_steps):
                self._rest_until = now + max(1.0, cfg.exploration_rest_s)
                self._explore_steps = 0
                self._session_started = None
                self._publish(
                    {
                        "type": "proactive_decision",
                        "action": "rest",
                        "reason": "budget_exploration_atteint",
                        "moved": False,
                    }
                )
                return False

        amount = max(5.0, min(30.0, float(decision["amount"])))
        pan_delta = tilt_delta = 0.0
        if action == "left":
            pan_delta = amount
        elif action == "right":
            pan_delta = -amount
        elif action == "up":
            tilt_delta = min(20.0, amount)
        elif action == "down":
            tilt_delta = -min(20.0, amount)

        try:
            limits = self._camera.limits
            target_pan = max(limits["pan_min"], min(limits["pan_max"], pos.pan + pan_delta))
            target_tilt = max(limits["tilt_min"], min(limits["tilt_max"], pos.tilt + tilt_delta))
            target_zone = self._zone(target_pan, target_tilt)
            current_zone = self._zone(pos.pan, pos.tilt)
            if target_zone == current_zone or self._zone_visited_recently(target_zone, now, cfg):
                with self._lock:
                    self._avoid_zone = target_zone
                self._publish(
                    {
                        "type": "proactive_decision",
                        "action": action,
                        "reason": "zone_deja_inspectee_recemment",
                        "moved": False,
                        "zone": target_zone,
                    }
                )
                return False
        except Exception:
            target_zone = ""

        result = self._camera.move(
            owner="proactive:explore",
            priority=Priority.EXPLORATION,
            pan=pan_delta,
            tilt=tilt_delta,
        )
        if not result.get("ok"):
            with self._lock:
                self._last_error = f"mouvement_refuse:{result.get('reason')}"
            self._publish(
                {
                    "type": "proactive_decision",
                    "action": action,
                    "reason": f"mouvement_refuse:{result.get('reason')}",
                    "moved": False,
                }
            )
            return False
        with self._lock:
            self._explore_steps += 1
            self._avoid_zone = None
            self._visited[target_zone] = now
            self._last_error = None
        self._publish(
            {
                "type": "proactive_decision",
                "action": action,
                "amount": round(amount, 1),
                "reason": decision["reason"],
                "moved": True,
                "zone": target_zone,
                "camera_position": result.get("position"),
                "steps": self._explore_steps,
            }
        )
        return True

    # ------------------------------------------------------------- cycle
    async def run_once(self, now: float | None = None, *, force: bool = False) -> dict[str, Any] | None:
        """Exécute au plus un cycle (observation puis décision d'exploration)."""
        if not self._cycle_lock.acquire(blocking=False):
            return None
        try:
            return await self._run_once_locked(now, force=force)
        finally:
            self._cycle_lock.release()

    async def _run_once_locked(self, now: float | None, *, force: bool) -> dict[str, Any] | None:
        cfg = _cfg(self._settings_provider())
        now_t = self._clock() if now is None else float(now)
        mode = self._camera.mode
        if not cfg.enabled or self._camera.is_emergency or mode == "follow":
            if cfg.enabled and not self._camera.is_emergency and mode == "follow":
                self._sync_led(cfg)
            return None
        if not (cfg.observation_enabled or cfg.exploration_enabled or cfg.spontaneous_enabled):
            return None
        with self._lock:
            followup_at = self._followup_at
            paused = now_t < self._paused_until
            followup_due = followup_at is not None and now_t >= followup_at and not paused
            manual_followup = followup_due
            if followup_due:
                self._followup_at = None
            idle_for = now_t - self._last_activity
            idle = idle_for >= cfg.exploration_idle_s
            next_due = self._next_due
            if not force and not followup_due:
                if paused or not idle or now_t < next_due:
                    return None
            if force:
                followup_due = False
                manual_followup = False
            self._busy = True

        # Désactiver l'observation coupe aussi l'exploration qui en dépend.
        observe_enabled = cfg.observation_enabled and (not cfg.exploration_enabled or cfg.observation_enabled)
        scene: SceneAnalysis | None = None
        observed = False
        try:
            if observe_enabled:
                try:
                    frame = self._frame_provider()
                except Exception as exc:  # noqa: BLE001
                    frame = None
                    self._set_error(f"frame:{exc}")
                if frame is not None:
                    scene = await self._observe(
                        frame, now_t, cfg, force=force or followup_due, manual_followup=manual_followup
                    )
                    observed = scene is not None
                else:
                    self._set_error("camera_indisponible")

            moved = False
            if (
                cfg.exploration_enabled
                and cfg.observation_enabled
                and not manual_followup
                and (idle_for >= cfg.exploration_idle_s or force)
            ):
                moved = await self._maybe_explore(scene, now_t, cfg)

            with self._lock:
                if moved:
                    self._next_due = now_t + max(0.5, cfg.exploration_dwell_s)
                else:
                    self._next_due = now_t + max(0.5, cfg.observation_interval_s)
            self._sync_led(cfg)
            return {
                "now": now_t,
                "observed": observed,
                "moved": moved,
                "manual_followup": manual_followup,
                "scene_description": scene.description if scene is not None else None,
            }
        finally:
            with self._lock:
                self._busy = False

    def _publish(self, payload: dict[str, Any]) -> None:
        if self._bus is None:
            return
        try:
            self._bus.publish(payload)
        except Exception:
            self._log.debug("Publication proactive impossible", exc_info=True)
