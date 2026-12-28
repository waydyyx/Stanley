"""Outils réels donnés au LLM pour percevoir, se déplacer et se souvenir.

Chaque outil exécute une capacité élémentaire (capture, analyse de scène,
mouvement borné, zoom, mémoire, pointage, regard utilisateur) et retourne un
résultat structuré. Le LLM choisit lui-même les outils et leur ordre ; aucun
outil n'exécute de trajectoire fixe cachée. La recherche d'objet est bornée :
chaque déplacement décidé par le LLM consomme le budget de la recherche en cours.
"""

from __future__ import annotations

import re
import threading
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import AgentSettings
from ..memory.store import MemoryStore  # noqa: F401 - réexport pratique pour les tests
from ..memory.visual import VisualMemory
from ..vision.camera_manager import CameraManager, Priority
from ..vision.gaze import FOV_H_DEG, FOV_V_DEG
from ..vision.pointing import PointingObservation, match_pointed_objects
from ..vision.scene import SceneAnalysis, SceneError, SceneObject, SceneAnalyzer

FRESH_SCENE_S = 2.5


class ToolError(RuntimeError):
    """Erreur métier d'un outil, retournée au LLM sans interrompre la boucle."""


def _norm(value: str) -> str:
    raw = unicodedata.normalize("NFKD", (value or "").lower())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = re.sub(r"[^a-z0-9]+", " ", raw)
    return re.sub(r"\s+", " ", raw).strip()


def _agent_settings(source: Any) -> AgentSettings:
    if isinstance(source, AgentSettings):
        return source
    cfg = getattr(source, "agent", None)
    return cfg if isinstance(cfg, AgentSettings) else AgentSettings()


@dataclass
class AgentContext:
    frame_provider: Callable[[], np.ndarray | None]
    scene_analyzer: SceneAnalyzer
    memory: VisualMemory
    camera: CameraManager
    settings_provider: Callable[[], Any]
    pointing_provider: Callable[[], Any] | None = None
    look_at_user: Callable[[], dict] | None = None
    led: Any | None = None
    event_cb: Callable[[dict], None] | None = None
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    motion_settle_s: float = 0.35
    cancel_event: threading.Event = field(default_factory=threading.Event)
    lock: threading.RLock = field(default_factory=threading.RLock)
    last_scene: SceneAnalysis | None = None
    last_scene_ts: float = 0.0
    last_capture_ts: float = 0.0
    last_frame_shape: tuple[int, ...] | None = None
    last_luma: float | None = None
    search: dict[str, Any] | None = None
    notes_store: Any | None = None
    scene: Any | None = None
    scene_library: Any | None = None
    generator: Any | None = None
    skill_store: Any | None = None
    routine_store: Any | None = None
    voice_lexicon: Any | None = None
    learning: Any | None = None
    golden_suite: Any | None = None
    self_improve: Any | None = None
    web_studio: Any | None = None

    def agent_settings(self) -> AgentSettings:
        return _agent_settings(self.settings_provider())

    def reset(self) -> None:
        with self.lock:
            self.last_scene = None
            self.last_scene_ts = 0.0
            self.last_capture_ts = 0.0
            self.last_frame_shape = None
            self.last_luma = None
            self.search = None
        self.cancel_event.clear()


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: str
    fn: Callable[..., dict]


class ToolRegistry:
    def __init__(self, ctx: AgentContext) -> None:
        self.ctx = ctx
        self._tools: dict[str, ToolSpec] = {}

    def register(self, name: str, description: str, parameters: str, fn: Callable[..., dict]) -> None:
        self._tools[name] = ToolSpec(name=name, description=description, parameters=parameters, fn=fn)

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def catalog(self) -> str:
        lines = []
        for spec in self._tools.values():
            lines.append(f"- {spec.name}({spec.parameters}) : {spec.description}")
        return "\n".join(lines)

    def execute(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        spec = self._tools.get((name or "").strip())
        if spec is None:
            return {"ok": False, "error": "outil_inconnu", "tool": name}
        if self.ctx.cancel_event.is_set():
            return {"ok": False, "error": "annule", "tool": name}
        arguments = args if isinstance(args, dict) else {}
        try:
            result = spec.fn(**arguments)
        except ToolError as exc:
            return {"ok": False, "error": str(exc), "tool": name}
        except TypeError as exc:
            return {"ok": False, "error": "arguments_invalides", "detail": str(exc), "tool": name}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": "erreur_outil", "detail": str(exc), "tool": name}
        finally:
            # Le bail de l'outil protège ses mouvements/vérifications pendant
            # l'action ; une fois l'outil rendu, l'action suivante du même
            # agent (ou une priorité différente) ne doit pas être bloquée.
            try:
                self.ctx.camera.release_actor("agent:")
            except Exception:
                pass
        if not isinstance(result, dict):
            result = {"ok": True, "result": result}
        result.setdefault("tool", name)
        return result


# ------------------------------------------------------------------ helpers
def _capture_frame(ctx: AgentContext) -> np.ndarray:
    try:
        frame = ctx.frame_provider()
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"camera_indisponible:{exc}") from exc
    if frame is None or getattr(frame, "size", 0) == 0:
        raise ToolError("camera_indisponible")
    return frame


def _inspect(ctx: AgentContext, *, frame: np.ndarray | None = None, update_memory: bool = True) -> SceneAnalysis:
    frame = frame if frame is not None else _capture_frame(ctx)
    pos = ctx.camera.position
    try:
        scene = ctx.scene_analyzer.analyze_frame(frame, pan=pos.pan, tilt=pos.tilt)
    except SceneError as exc:
        raise ToolError(f"analyse_indisponible:{exc}") from exc
    except Exception as exc:  # noqa: BLE001
        raise ToolError(f"analyse_indisponible:{exc}") from exc
    cfg = ctx.agent_settings()
    with ctx.lock:
        ctx.last_scene = scene
        ctx.last_scene_ts = ctx.clock()
    if update_memory and cfg.visual_memory_enabled:
        try:
            ctx.memory.update_from_scene(
                scene.objects,
                pan=pos.pan,
                tilt=pos.tilt,
                zoom=pos.zoom,
                min_confidence=cfg.memory_min_confidence,
                remember_new=True,
            )
        except Exception:
            pass
    return scene


def _find_scene_object(scene: SceneAnalysis | None, name: str) -> SceneObject | None:
    if scene is None:
        return None
    query = _norm(name)
    if not query:
        return None
    best: tuple[float, SceneObject] | None = None
    q_tokens = [t for t in query.split() if len(t) >= 2]
    for obj in scene.objects:
        oname = _norm(obj.name)
        score = 0.0
        if oname == query:
            score = 5.0
        elif query in oname or oname in query:
            score = 3.0
        else:
            o_tokens = set(oname.split())
            overlap = len(set(q_tokens) & o_tokens)
            score = overlap * 1.0 + (0.3 if any(t in oname for t in q_tokens if len(t) >= 3) else 0.0)
        if score > 0.5 and (best is None or score > best[0]):
            best = (score, obj)
    return best[1] if best else None


def _find_memory_object(ctx: AgentContext, name: str):
    try:
        return ctx.memory.get(name)
    except Exception:
        return None


def _obj_sort_key(obj: Any) -> str:
    return _norm(str(getattr(obj, "name", "") or ""))


def _aim_at(ctx: AgentContext, obj: Any, *, priority: Priority, owner: str = "agent:aim") -> dict:
    cx, cy = float(obj.cx), float(obj.cy)
    dx, dy = cx - 0.5, cy - 0.5
    if abs(dx) <= 0.12 and abs(dy) <= 0.12:
        return {"ok": True, "moved": False, "centered": True, "position": ctx.camera.position}
    pan = max(-12.0, min(12.0, -dx * FOV_H_DEG * 0.75))
    tilt = max(-8.0, min(8.0, -dy * FOV_V_DEG * 0.75))
    result = ctx.camera.move(owner=owner, priority=priority, pan=pan, tilt=tilt)
    result["moved"] = bool(result.get("ok"))
    result["centered"] = False
    return result


def _position_dict(ctx: AgentContext) -> dict[str, float]:
    pos = ctx.camera.position
    return {"pan": round(pos.pan, 2), "tilt": round(pos.tilt, 2), "zoom": round(pos.zoom, 2)}


def _wait_settle(ctx: AgentContext) -> None:
    try:
        if ctx.motion_settle_s > 0:
            ctx.sleep(ctx.motion_settle_s)
    except Exception:
        pass


def _verify_after_move(ctx: AgentContext, name: str) -> tuple[bool, SceneAnalysis | None, SceneObject | None]:
    _wait_settle(ctx)
    try:
        scene = _inspect(ctx)
    except ToolError:
        return False, None, None
    found = _find_scene_object(scene, name)
    if found is not None:
        pos = ctx.camera.position
        try:
            ctx.memory.verify(
                found.name, cx=found.cx, cy=found.cy, confidence=found.confidence,
                pan=pos.pan, tilt=pos.tilt, zoom=pos.zoom,
            )
        except Exception:
            pass
    else:
        try:
            ctx.memory.touch_missed(name)
        except Exception:
            pass
    return found is not None, scene, found


def _fresh_scene_for_pointing(ctx: AgentContext, now: float) -> SceneAnalysis:
    with ctx.lock:
        cached = ctx.last_scene
        age = now - ctx.last_scene_ts
    if cached is not None and age <= FRESH_SCENE_S:
        return cached
    return _inspect(ctx)


# ---------------------------------------------------------- construction outils
def build_tool_registry(ctx: AgentContext) -> ToolRegistry:
    reg = ToolRegistry(ctx)

    def capture_image() -> dict:
        frame = _capture_frame(ctx)
        gray = frame
        try:
            import cv2

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            luma = float(np.mean(gray)) / 255.0
        except Exception:
            luma = None
        now = ctx.clock()
        with ctx.lock:
            ctx.last_capture_ts = now
            ctx.last_frame_shape = tuple(int(v) for v in frame.shape)
            ctx.last_luma = luma
        return {
            "ok": True,
            "width": int(frame.shape[1]) if frame.ndim >= 2 else 0,
            "height": int(frame.shape[0]) if frame.ndim >= 2 else 0,
            "luma": None if luma is None else round(luma, 3),
            "fresh": True,
            "stored_to_disk": False,
            "camera_position": _position_dict(ctx),
        }

    def inspect_environment() -> dict:
        frame = _capture_frame(ctx)
        scene = _inspect(ctx, frame=frame)
        cfg = ctx.agent_settings()
        return {
            "ok": True,
            "scene": scene.to_dict(),
            "camera_position": _position_dict(ctx),
            "memory_enabled": cfg.visual_memory_enabled,
            "stored_to_disk": False,
        }

    def move_camera(direction: str = "", amount: float = 10.0, **extra: Any) -> dict:
        if extra:
            raise ToolError("arguments_invalides")
        dir_ = _norm(str(direction or ""))
        aliases = {
            "left": "left", "gauche": "left", "droite": "right", "right": "right",
            "haut": "up", "up": "up", "bas": "down", "down": "down",
            "monte": "up", "descend": "down",
        }
        dir_ = aliases.get(dir_, dir_)
        if dir_ not in ("left", "right", "up", "down"):
            raise ToolError("direction_invalide")
        try:
            amount = float(amount)
        except (TypeError, ValueError) as exc:
            raise ToolError("montant_invalide") from exc
        if amount <= 0:
            raise ToolError("montant_invalide")
        cfg = ctx.agent_settings()
        now = ctx.clock()
        search_counted = False
        with ctx.lock:
            search = ctx.search
            if search is not None:
                if now - float(search["started"]) > float(search["timeout"]):
                    return {
                        "ok": False, "error": "recherche_delai_depasse",
                        "search_moves_used": search["moves"], "search_max_moves": search["max_moves"],
                        "position": _position_dict(ctx),
                    }
                if search["moves"] >= search["max_moves"]:
                    return {
                        "ok": False, "error": "recherche_limite_mouvements",
                        "search_moves_used": search["moves"], "search_max_moves": search["max_moves"],
                        "position": _position_dict(ctx),
                    }
        before = _position_dict(ctx)
        limits = ctx.camera.limits
        if dir_ in ("left", "right"):
            axis = "pan"
            sign = 1.0 if dir_ == "left" else -1.0
            step_max = 30.0
            lo, hi = float(limits["pan_min"]), float(limits["pan_max"])
        else:
            axis = "tilt"
            sign = 1.0 if dir_ == "up" else -1.0
            step_max = 20.0
            lo, hi = float(limits["tilt_min"]), float(limits["tilt_max"])
        start = float(before.get(axis, 0.0))
        requested_target = start + sign * amount
        target = max(lo, min(hi, requested_target))
        limit_hit = abs(requested_target - target) > 0.05
        remaining = target - start
        if abs(remaining) <= 1e-6 and limit_hit:
            result: dict[str, Any] = {"ok": True, "reason": "deja_en_butee", "position": dict(before)}
        else:
            result = {"ok": False, "reason": "mouvement_non_execute", "position": dict(before)}
        steps = 0
        previous = start
        while abs(remaining) > 1e-6 and steps < 200:
            step = max(-step_max, min(step_max, remaining))
            result = ctx.camera.move(
                owner="agent:move_camera",
                priority=Priority.EXPLICIT,
                pan=step if axis == "pan" else 0.0,
                tilt=step if axis == "tilt" else 0.0,
            )
            steps += 1
            if not result.get("ok"):
                break
            pos = result.get("position") or _position_dict(ctx)
            now_val = float(pos.get(axis, previous))
            if abs(now_val - previous) < 1e-9:
                break
            previous = now_val
            remaining = target - now_val
        if result.get("ok"):
            with ctx.lock:
                if ctx.search is not None:
                    ctx.search["moves"] += 1
                    search_counted = True
                    result["search_moves_used"] = ctx.search["moves"]
                    result["search_max_moves"] = ctx.search["max_moves"]
        after = _position_dict(ctx)
        actual_pan = round(float(after.get("pan", 0.0)) - float(before.get("pan", 0.0)), 2)
        actual_tilt = round(float(after.get("tilt", 0.0)) - float(before.get("tilt", 0.0)), 2)
        result["direction"] = dir_
        result["requested_degrees"] = round(amount, 2)
        result["applied_degrees"] = {"pan": actual_pan, "tilt": actual_tilt}
        result["reached_position"] = {
            "pan": round(float(after.get("pan", 0.0)), 2),
            "tilt": round(float(after.get("tilt", 0.0)), 2),
        }
        result["steps"] = steps
        result["limit_reached"] = bool(result.get("ok")) and limit_hit
        if result.get("ok"):
            if axis == "pan":
                angle = actual_pan
                direction_label = "gauche" if angle >= 0 else "droite"
                result["message"] = (
                    f"Caméra déplacée de {abs(angle):.1f}° vers {direction_label} "
                    f"(pan réel {result['reached_position']['pan']:.1f}°)."
                )
            else:
                angle = actual_tilt
                direction_label = " haut" if angle >= 0 else " bas"
                result["message"] = (
                    f"Caméra déplacée de {abs(angle):.1f}° vers le{direction_label} "
                    f"(tilt réel {result['reached_position']['tilt']:.1f}°)."
                )
        if search_counted:
            result["search"] = True
        return result

    def look_at_object(object_name: str = "") -> dict:
        name = str(object_name or "").strip()
        if not name:
            raise ToolError("nom_objet_manquant")
        scene = _inspect(ctx)
        found = _find_scene_object(scene, name)
        memory_obj = _find_memory_object(ctx, name)
        source = "scene_actuelle"
        looked_from_memory = False
        if found is None and memory_obj is not None:
            last_pan, last_tilt = memory_obj.last_pan, memory_obj.last_tilt
            if last_pan is not None or last_tilt is not None:
                moved = ctx.camera.move(
                    owner="agent:look_memory",
                    priority=Priority.CONVERSATION,
                    absolute_pan=float(last_pan if last_pan is not None else 0.0),
                    absolute_tilt=float(last_tilt if last_tilt is not None else 0.0),
                )
                if not moved.get("ok"):
                    return {
                        "ok": False, "found": False, "verified": False,
                        "error": str(moved.get("reason", "mouvement_refuse")),
                        "memory": memory_obj.to_dict(),
                    }
                looked_from_memory = True
                _wait_settle(ctx)
                scene = _inspect(ctx)
                found = _find_scene_object(scene, name)
                source = "memoire_verifiee"
        if found is None:
            if memory_obj is not None:
                try:
                    ctx.memory.touch_missed(memory_obj.name)
                except Exception:
                    pass
                return {
                    "ok": True,
                    "found": False,
                    "verified": False,
                    "reason": "absent_de_la_zone_memorisee" if looked_from_memory else "absent_de_la_vue_actuelle",
                    "message": "L'objet n'est pas confirmé visuellement pour l'instant.",
                    "memory": memory_obj.to_dict(),
                    "camera_position": _position_dict(ctx),
                }
            return {
                "ok": True,
                "found": False,
                "verified": False,
                "reason": "objet_inconnu_et_non_visible",
                "message": "Je n'ai aucune trace visuelle confirmée de cet objet.",
                "camera_position": _position_dict(ctx),
            }
        aim = _aim_at(ctx, found, priority=Priority.CONVERSATION, owner="agent:look_object")
        if not aim.get("ok"):
            return {
                "ok": False, "found": True, "verified": False,
                "error": str(aim.get("reason", "mouvement_refuse")),
                "object": found.to_dict(), "source": source,
            }
        verified = True
        final_obj = found
        if aim.get("moved"):
            verified, _, final_found = _verify_after_move(ctx, name)
            if final_found is not None:
                final_obj = final_found
        pos = ctx.camera.position
        if verified:
            try:
                ctx.memory.verify(
                    final_obj.name, cx=final_obj.cx, cy=final_obj.cy,
                    confidence=final_obj.confidence, pan=pos.pan, tilt=pos.tilt, zoom=pos.zoom,
                )
            except Exception:
                pass
        return {
            "ok": True,
            "found": True,
            "verified": verified,
            "source": source,
            "moved": bool(aim.get("moved")),
            "centered": bool(aim.get("centered")) or (
                verified and abs(final_obj.cx - 0.5) <= 0.12 and abs(final_obj.cy - 0.5) <= 0.12
            ),
            "object": final_obj.to_dict(),
            "camera_position": _position_dict(ctx),
        }

    def center_object(object_name: str = "") -> dict:
        name = str(object_name or "").strip()
        if not name:
            raise ToolError("nom_objet_manquant")
        scene = _inspect(ctx)
        found = _find_scene_object(scene, name)
        if found is None:
            return {
                "ok": True, "found": False, "verified": False, "centered": False,
                "reason": "objet_non_visible_dans_image_courante",
                "camera_position": _position_dict(ctx),
            }
        verified = True
        steps = 0
        obj = found
        for _ in range(2):
            aim = _aim_at(ctx, obj, priority=Priority.CONVERSATION, owner="agent:center")
            if not aim.get("ok"):
                return {
                    "ok": False, "found": True, "verified": False, "centered": False,
                    "error": str(aim.get("reason", "mouvement_refuse")),
                    "object": obj.to_dict(), "camera_position": _position_dict(ctx),
                }
            if not aim.get("moved"):
                break
            steps += 1
            verified, _, new_obj = _verify_after_move(ctx, name)
            if new_obj is None:
                break
            obj = new_obj
            if abs(obj.cx - 0.5) <= 0.12 and abs(obj.cy - 0.5) <= 0.12:
                break
        centered = bool(
            verified and abs(obj.cx - 0.5) <= 0.12 and abs(obj.cy - 0.5) <= 0.12
        )
        return {
            "ok": True,
            "found": verified,
            "verified": verified,
            "centered": centered,
            "steps": steps,
            "object": obj.to_dict(),
            "camera_position": _position_dict(ctx),
        }

    def search_object(object_name: str = "") -> dict:
        name = str(object_name or "").strip()
        if not name:
            raise ToolError("nom_objet_manquant")
        cfg = ctx.agent_settings()
        now = ctx.clock()
        with ctx.lock:
            session = ctx.search
            same = session is not None and session.get("name_norm") == _norm(name)
            if session is not None and not same:
                session = None
            if session is None:
                session = {
                    "name": name,
                    "name_norm": _norm(name),
                    "started": now,
                    "timeout": float(cfg.search_timeout_s),
                    "moves": 0,
                    "max_moves": max(1, int(cfg.search_max_moves)),
                }
                ctx.search = session
            session_snapshot = dict(session)
        scene = _inspect(ctx)
        found = _find_scene_object(scene, name)
        if found is not None:
            aim = _aim_at(ctx, found, priority=Priority.CONVERSATION, owner="agent:search")
            if not aim.get("ok"):
                return {
                    "ok": False, "found": True, "verified": False,
                    "error": str(aim.get("reason", "mouvement_refuse")),
                    "object": found.to_dict(),
                    "moves_used": int(session_snapshot["moves"]),
                    "max_moves": int(session_snapshot["max_moves"]),
                }
            verified = True
            final_obj = found
            if aim.get("moved"):
                verified, _, new_obj = _verify_after_move(ctx, name)
                if new_obj is not None:
                    final_obj = new_obj
            if verified:
                with ctx.lock:
                    if ctx.search is not None and ctx.search.get("name_norm") == _norm(name):
                        ctx.search = None
                pos = ctx.camera.position
                try:
                    ctx.memory.verify(
                        final_obj.name, cx=final_obj.cx, cy=final_obj.cy, confidence=final_obj.confidence,
                        pan=pos.pan, tilt=pos.tilt, zoom=pos.zoom,
                    )
                except Exception:
                    pass
            return {
                "ok": True,
                "found": True,
                "verified": verified,
                "object": final_obj.to_dict(),
                "moves_used": int(session_snapshot["moves"]),
                "max_moves": int(session_snapshot["max_moves"]),
                "camera_position": _position_dict(ctx),
            }
        elapsed = ctx.clock() - float(session_snapshot["started"])
        moves = int(session_snapshot["moves"])
        max_moves = int(session_snapshot["max_moves"])
        if elapsed > float(session_snapshot["timeout"]) or moves >= max_moves:
            try:
                ctx.memory.touch_missed(name)
            except Exception:
                pass
            reason = "delai_depasse" if elapsed > float(session_snapshot["timeout"]) else "limite_mouvements_atteinte"
            return {
                "ok": True,
                "found": False,
                "verified": False,
                "search_finished": True,
                "reason": reason,
                "message": "Je n'ai pas de confirmation visuelle suffisante : je ne peux pas dire que l'objet est là.",
                "moves_used": moves,
                "max_moves": max_moves,
                "elapsed_s": round(elapsed, 2),
                "timeout_s": float(session_snapshot["timeout"]),
                "camera_position": _position_dict(ctx),
            }
        return {
            "ok": True,
            "found": False,
            "verified": False,
            "search_finished": False,
            "reason": "non_visible_ici",
            "message": "Pas encore vu ici. Choisis une autre direction à explorer (move_camera) puis rappelle search_object.",
            "moves_used": moves,
            "max_moves": max_moves,
            "moves_remaining": max_moves - moves,
            "elapsed_s": round(elapsed, 2),
            "timeout_s": float(session_snapshot["timeout"]),
            "camera_position": _position_dict(ctx),
        }

    def zoom_by(direction: int, step: float) -> dict:
        cfg = ctx.agent_settings()
        if not cfg.zoom_enabled:
            return {"ok": False, "error": "zoom_desactive", "position": _position_dict(ctx)}
        try:
            step = float(step)
        except (TypeError, ValueError) as exc:
            raise ToolError("pas_invalide") from exc
        step = max(0.25, min(5.0, step))
        limits = ctx.camera.limits
        current = float(ctx.camera.position.zoom)
        target = max(float(limits["zoom_min"]), min(float(limits["zoom_max"]), current + direction * step))
        if abs(target - current) < 1e-6:
            return {
                "ok": True, "changed": False, "zoom_requested": round(target, 2),
                "limit_reached": True, "confirmed": False,
                "note": "Limite de zoom logicielle atteinte.",
                "position": _position_dict(ctx),
            }
        result = ctx.camera.set_zoom(target, owner="agent:zoom", priority=Priority.EXPLICIT)
        if not result.get("ok"):
            return {"ok": False, "error": str(result.get("reason", "mouvement_refuse")), **result}
        return {
            "ok": True,
            "changed": True,
            "zoom_requested": round(target, 2),
            "previous_zoom": round(current, 2),
            "confirmed": False,
            "note": "Commande UVC envoyée ; le matériel ne fournit pas de retour de confirmation du zoom.",
            "position": result.get("position"),
        }

    def zoom_in(step: float = 1.0) -> dict:
        return zoom_by(+1, step)

    def zoom_out(step: float = 1.0) -> dict:
        return zoom_by(-1, step)

    def remember_object(
        name: str = "",
        description: str = "",
        location: str = "",
        cx: float | None = None,
        cy: float | None = None,
        confidence: float = 0.8,
        user_info: str = "",
    ) -> dict:
        cfg = ctx.agent_settings()
        if not cfg.visual_memory_enabled:
            raise ToolError("memoire_visuelle_desactivee")
        if not str(name or "").strip():
            raise ToolError("nom_objet_manquant")
        pos = ctx.camera.position
        obj = ctx.memory.remember(
            name, description=description, location=location, cx=cx, cy=cy,
            confidence=confidence, user_info=user_info, source="agent",
            pan=pos.pan, tilt=pos.tilt, zoom=pos.zoom, persistent=True,
        )
        assert obj is not None
        event = {"type": "visual_memory_updated", "action": "remember", "object": obj.name}
        if ctx.event_cb is not None:
            try:
                ctx.event_cb(event)
            except Exception:
                pass
        return {"ok": True, "object": obj.to_dict(), "memory": ctx.memory.stats()}

    def get_visual_memory(query: str | None = None, limit: int = 10) -> dict:
        try:
            limit = max(1, min(int(limit), 50))
        except (TypeError, ValueError):
            limit = 10
        cfg = ctx.agent_settings()
        if query and str(query).strip():
            objects = [obj.to_dict() for obj in ctx.memory.search(str(query), limit=limit)]
        else:
            objects = [obj.to_dict() for obj in ctx.memory.list_objects(limit=limit)]
        now = time.time()
        for obj in objects:
            try:
                from datetime import datetime

                age = max(0.0, now - datetime.fromisoformat(obj["last_seen"]).timestamp())
                obj["age_s"] = round(age, 1)
                obj["stale"] = age > 120.0
            except Exception:
                pass
        return {
            "ok": True,
            "query": query,
            "objects": objects,
            "recent_observations": ctx.memory.recent(min(limit, 10)),
            "stats": ctx.memory.stats(),
            "note": "La dernière position mémorisée n'est pas une preuve actuelle : vérifie par la vision avant d'affirmer.",
        }

    def get_camera_position() -> dict:
        state = ctx.camera.state() if hasattr(ctx.camera, "state") else {}
        led = (
            ctx.led.get_status()
            if ctx.led is not None
            else {"supported": False, "reason": "controleur_led_non_configure", "actual": "inconnu"}
        )
        return {
            "ok": True,
            "position": _position_dict(ctx),
            "limits": ctx.camera.limits,
            "camera_state": state,
            "led": led,
        }

    def get_pointed_object() -> dict:
        cfg = ctx.agent_settings()
        if ctx.pointing_provider is None:
            return {"ok": True, "pointing_present": False, "reason": "pointage_indisponible"}
        try:
            raw = ctx.pointing_provider()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "pointing_present": False, "reason": f"pointage_erreur:{exc}"}
        if raw is None:
            return {"ok": True, "pointing_present": False, "reason": "aucun_pointage"}
        if isinstance(raw, dict):
            if not raw.get("present") and "pointing_present" not in raw:
                return {"ok": True, "pointing_present": False, "reason": raw.get("reason", "aucun_pointage")}
            try:
                pointing = PointingObservation(
                    present=bool(raw.get("present", raw.get("pointing_present", False))),
                    tip_x=float(raw.get("tip_x", 0.0)), tip_y=float(raw.get("tip_y", 0.0)),
                    direction_x=float(raw.get("direction_x", 0.0)), direction_y=float(raw.get("direction_y", 0.0)),
                    ray_end_x=float(raw.get("ray_end_x", 0.0)), ray_end_y=float(raw.get("ray_end_y", 0.0)),
                    confidence=float(raw.get("confidence", 0.0)), reason=str(raw.get("reason", "")),
                )
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "pointing_present": False, "reason": f"pointage_invalide:{exc}"}
        elif isinstance(raw, PointingObservation):
            pointing = raw
        else:
            return {"ok": True, "pointing_present": False, "reason": "aucun_pointage"}
        if not pointing.present:
            return {"ok": True, "pointing_present": False, "reason": pointing.reason or "aucun_pointage"}
        if pointing.confidence < cfg.pointing_confidence:
            return {
                "ok": True, "pointing_present": True, "matched": False,
                "confidence": pointing.confidence,
                "reason": "confiance_pointage_insuffisante",
            }
        now = ctx.clock()
        try:
            scene = _fresh_scene_for_pointing(ctx, now)
        except ToolError as exc:
            return {"ok": False, "pointing_present": True, "reason": str(exc)}
        aspect = 4.0 / 3.0
        match = match_pointed_objects(
            pointing, scene.objects, aspect=aspect,
            cone_deg=cfg.pointing_cone_deg, ambiguity_margin=cfg.pointing_ambiguity_margin,
        )
        return {
            "ok": True,
            "pointing": pointing.to_dict(),
            "pointing_present": True,
            "matched": match["primary"] is not None,
            "primary": match["primary"],
            "candidates": match["candidates"],
            "ambiguous": match["ambiguous"],
            "ask_user_if_ambiguous": bool(match["ambiguous"]),
            "scene_description": scene.description,
            "note": "Si ambigu, demande à l'utilisateur lequel des candidats il désigne.",
        }

    def look_at_user() -> dict:
        if ctx.look_at_user is None:
            return {"ok": False, "error": "regard_utilisateur_indisponible"}
        try:
            result = ctx.look_at_user()
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": f"regard_impossible:{exc}"}
        return dict(result) if isinstance(result, dict) else {"ok": bool(result)}

    reg.register(
        "capture_image",
        "Capture la dernière image de la caméra en mémoire (jamais sur disque) et donne sa fraîcheur.",
        "",
        capture_image,
    )
    reg.register(
        "inspect_environment",
        "Analyse l'image actuelle avec le VLM : description, personnes, objets localisés et confiance.",
        "",
        inspect_environment,
    )
    reg.register(
        "move_camera",
        "Déplace la caméra : direction left/right/up/down et amount en degrés (borné).",
        "direction: str, amount: number = 10",
        move_camera,
    )
    reg.register(
        "look_at_object",
        "Cherche un objet dans l'image actuelle ou sa dernière zone mémorisée, vérifie par la vision et oriente la caméra vers lui.",
        "object_name: str",
        look_at_object,
    )
    reg.register(
        "center_object",
        "Centre dans l'image un objet actuellement visible (correction bornée + vérification visuelle).",
        "object_name: str",
        center_object,
    )
    reg.register(
        "search_object",
        "Recherche un objet de façon bornée (max déplacements et durée). Ne prétend trouver que si la vision le confirme.",
        "object_name: str",
        search_object,
    )
    reg.register("zoom_in", "Rapproche via le zoom UVC si activé (sans simuler un zoom inexistant).", "step: number = 1.0", zoom_in)
    reg.register("zoom_out", "Élargit via le zoom UVC si activé (sans simuler un zoom inexistant).", "step: number = 1.0", zoom_out)
    reg.register(
        "remember_object",
        "Mémorise un objet observé (nom, description, emplacement, position image, confiance, info utilisateur).",
        "name: str, description?: str, location?: str, cx?: number, cy?: number, confidence?: number, user_info?: str",
        remember_object,
    )
    reg.register(
        "get_visual_memory",
        "Consulte la mémoire visuelle structurée (objets, dernière position, fraîcheur) avec filtre optionnel.",
        "query?: str, limit: int = 10",
        get_visual_memory,
    )
    reg.register("get_camera_position", "Donne la position/état réels de la caméra, les limites et l'état de la LED.", "", get_camera_position)
    reg.register(
        "get_pointed_object",
        "Associe le doigt pointé aux objets de la scène ; signale l'ambiguïté pour demander confirmation.",
        "",
        get_pointed_object,
    )
    reg.register(
        "look_at_user",
        "Ramène le regard vers le visage de l'utilisateur (détection visage + correction bornée).",
        "",
        look_at_user,
    )

    # ------------------------------------------------------ outils scène 3D
    if ctx.scene is not None:
        scene = ctx.scene

        def _scene_call(fn, *args, **kwargs) -> dict:
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                raise ToolError(str(exc)) from exc

        def get_scene_objects(name_contains: str | None = None) -> dict:
            return _scene_call(scene.get_scene_objects, name_contains=name_contains)

        def get_object_properties(name: str | None = None, id: int | None = None) -> dict:
            return _scene_call(scene.get_object_properties, name=name, id=id)

        def select_object(name: str | None = None, id: int | None = None, clear: bool = False) -> dict:
            return _scene_call(scene.select_object, name=name, id=id, clear=clear)

        def create_primitive(
            kind: str = "box",
            name: str | None = None,
            color: str | None = None,
            position: Any = None,
            rotation: Any = None,
            scale: Any = None,
            size: Any = None,
            material: dict | None = None,
            parent: Any = None,
            note: str = "",
        ) -> dict:
            return _scene_call(
                scene.create_primitive, kind, name=name, color=color, position=position,
                rotation=rotation, scale=scale, size=size, material=material, parent=parent, note=note,
            )

        def create_procedural_model(
            template: str = "robot",
            name: str | None = None,
            position: Any = None,
            rotation: Any = None,
            scale: Any = None,
            color: str | None = None,
            scale_factor: float = 1.0,
        ) -> dict:
            return _scene_call(
                scene.create_procedural_model, template, name=name, position=position,
                rotation=rotation, scale=scale, color=color, scale_factor=scale_factor,
            )

        def create_3d_object_from_prompt(
            prompt: str,
            name: str | None = None,
            position: Any = None,
            rotation: Any = None,
            scale: Any = None,
            color: str | None = None,
            use_adapter: bool = True,
        ) -> dict:
            if ctx.generator is None:
                raise ToolError("generateur_3d_indisponible")
            if ctx.routine_store is not None:
                try:
                    recipe = ctx.routine_store.find_recipe(f"{name or ''} {prompt}")
                    if recipe is not None:
                        prompt = f"{prompt} ({recipe['english_prompt']})"
                        if not color and recipe.get("color"):
                            color = str(recipe["color"])
                        if scale is None and recipe.get("scale") not in (None, 1.0):
                            s = float(recipe["scale"])
                            scale = [s, s, s]
                except Exception:
                    pass
            if ctx.generator.adapter.available() and ctx.event_cb is not None:
                try:
                    ctx.event_cb(
                        {
                            "type": "assistant_progress",
                            "phase": "generating_3d",
                            "delta": "Génération 3D ComfyUI + TRELLIS.2 en cours (~1 min)...",
                        }
                    )
                except Exception:
                    pass
            return _scene_call(
                ctx.generator.generate_text, prompt, name=name, position=position,
                rotation=rotation, scale=scale, color=color, use_adapter=use_adapter,
                async_swap=bool(ctx.generator.adapter.comfy_url),
            )

        def generate_3d_from_image(
            image_base64: str,
            prompt: str = "",
            name: str | None = None,
            position: Any = None,
            cols: int = 6,
            rows: int = 6,
        ) -> dict:
            if ctx.generator is None:
                raise ToolError("generateur_3d_indisponible")
            return _scene_call(
                ctx.generator.generate_from_image, image_base64, prompt=prompt,
                name=name, position=position, cols=cols, rows=rows,
            )

        def import_3d_model(
            name: str,
            model_url: str,
            position: Any = None,
            rotation: Any = None,
            scale: Any = None,
            color: str | None = None,
        ) -> dict:
            return _scene_call(
                scene.add_imported_model, name, model_url, position=position,
                rotation=rotation, scale=scale, color=color,
            )

        def delete_object(name: str | None = None, id: int | None = None) -> dict:
            return _scene_call(scene.delete_object, name=name, id=id)

        def duplicate_object(name: str | None = None, id: int | None = None, offset: Any = None) -> dict:
            return _scene_call(scene.duplicate_object, name=name, id=id, offset=offset)

        def group_objects(names: list[str], name: str | None = None) -> dict:
            return _scene_call(scene.group_objects, objects=list(names or []), name=name)

        def ungroup_object(name: str | None = None, id: int | None = None) -> dict:
            return _scene_call(scene.ungroup_objects, name=name, id=id)

        def set_position(name: str | None = None, id: int | None = None, position: Any = None) -> dict:
            return _scene_call(scene.set_object_position, name=name, id=id, position=position)

        def translate_object(
            name: str | None = None,
            id: int | None = None,
            dx: float | None = None,
            dy: float | None = None,
            dz: float | None = None,
            direction: str | None = None,
            distance: float | None = None,
            relative_to: str | None = None,
            relation: str | None = None,
            axis: str | None = None,
            objects: Any = None,
        ) -> dict:
            return _scene_call(
                scene.move_object, name=name, id=id, objects=objects, dx=dx, dy=dy, dz=dz,
                direction=direction, distance=distance, relative_to=relative_to, relation=relation, axis=axis,
            )

        def set_rotation(name: str | None = None, id: int | None = None, rotation: Any = None) -> dict:
            return _scene_call(scene.set_object_rotation, name=name, id=id, rotation=rotation)

        def rotate_object(
            name: str | None = None,
            id: int | None = None,
            axis: str = "y",
            degrees: float | None = None,
            mode: str = "relative",
            objects: Any = None,
        ) -> dict:
            return _scene_call(
                scene.rotate_object, name=name, id=id, objects=objects, axis=axis,
                degrees=degrees, mode=mode,
            )

        def set_scale(name: str | None = None, id: int | None = None, scale: Any = None) -> dict:
            return _scene_call(scene.set_object_scale, name=name, id=id, scale=scale)

        def scale_object(
            name: str | None = None,
            id: int | None = None,
            factor: float | None = None,
            axis: str | None = None,
            scale: Any = None,
            mode: str = "relative",
            objects: Any = None,
        ) -> dict:
            return _scene_call(
                scene.scale_object, name=name, id=id, objects=objects, factor=factor,
                axis=axis, scale=scale, mode=mode,
            )

        def set_material(
            name: str | None = None,
            id: int | None = None,
            color: str | None = None,
            material: dict | None = None,
            metalness: float | None = None,
            roughness: float | None = None,
            opacity: float | None = None,
            emissive: str | None = None,
            emissive_intensity: float | None = None,
            objects: Any = None,
        ) -> dict:
            return _scene_call(
                scene.set_material, name=name, id=id, objects=objects, color=color,
                material=material, metalness=metalness, roughness=roughness, opacity=opacity,
                emissive=emissive, emissive_intensity=emissive_intensity,
            )

        def align_objects(names: list[str], axis: str = "x", spacing: float | None = None) -> dict:
            return _scene_call(scene.align_objects, objects=list(names or []), axis=axis, spacing=spacing)

        def set_scene_mode(mode: str) -> dict:
            return _scene_call(scene.set_mode, mode)

        def undo_scene() -> dict:
            return _scene_call(scene.undo)

        def redo_scene() -> dict:
            return _scene_call(scene.redo)

        def new_scene(name: str | None = None) -> dict:
            return _scene_call(scene.reset, scene_name=(name or "scene"))

        def save_scene(name: str | None = None) -> dict:
            if ctx.scene_library is None:
                raise ToolError("bibliotheque_scenes_indisponible")
            return _scene_call(ctx.scene_library.save_scene, name)

        def load_scene(name: str) -> dict:
            if ctx.scene_library is None:
                raise ToolError("bibliotheque_scenes_indisponible")
            return _scene_call(ctx.scene_library.load_scene, name)

        def list_scenes() -> dict:
            if ctx.scene_library is None:
                raise ToolError("bibliotheque_scenes_indisponible")
            return {"ok": True, "scenes": ctx.scene_library.list_scenes()}

        def set_animation(
            name: str | None = None,
            id: int | None = None,
            kind: str = "rotate",
            speed: float = 1.0,
            amplitude: float = 0.25,
            axis: str = "y",
            objects: Any = None,
        ) -> dict:
            return _scene_call(
                scene.set_animation, name=name, id=id, objects=objects,
                kind=kind, speed=speed, amplitude=amplitude, axis=axis,
            )

        def list_lights() -> dict:
            return _scene_call(scene.list_lights)

        def add_light(
            kind: str = "point",
            name: str | None = None,
            color: str = "#ffffff",
            intensity: float = 1.0,
            position: Any = None,
            cast_shadow: bool = False,
        ) -> dict:
            return _scene_call(
                scene.add_light, kind, name=name, color=color,
                intensity=intensity, position=position, cast_shadow=cast_shadow,
            )

        def update_light(
            id: int,
            name: str | None = None,
            color: str | None = None,
            intensity: float | None = None,
            position: Any = None,
            cast_shadow: bool | None = None,
        ) -> dict:
            return _scene_call(
                scene.update_light, id, name=name, color=color,
                intensity=intensity, position=position, cast_shadow=cast_shadow,
            )

        def delete_light(id: int) -> dict:
            return _scene_call(scene.delete_light, id)

        scene_tools = [
            ("get_scene_objects", "Liste les objets de la scène 3D partagée (id, nom, type, position, rotation, échelle, taille, matériau).", "name_contains?: str", get_scene_objects),
            ("get_object_properties", "Donne les propriétés complètes d'un objet 3D (par nom ou id, sinon sélection).", "name?: str, id?: int", get_object_properties),
            ("select_object", "Sélectionne un objet 3D par nom/id (ou clear=true pour désélectionner).", "name?: str, id?: int, clear?: bool", select_object),
            ("create_primitive", "Crée une primitive 3D (box, sphere, cylinder, cone, plane, torus) dans la scène partagée.", "kind: str = box, name?, color?, position?: [x,y,z], rotation?: [rx,ry,rz] degrés, scale?: [sx,sy,sz], size?: [lx,ly,lz], material?: dict, parent?: str, note?: str", create_primitive),
            ("create_procedural_model", "Croquis rapide en primitives géométriques simples (low-poly). N'utilise cet outil QUE si l'utilisateur demande explicitement une forme rapide/simple ou si generate_3d_model échoue. template exact : village, foret, montagne, falaise, riviere, feu_de_camp, maison, bonhomme, piscine, chaise, table, arbre ou robot.", "template: str, name?, position?, rotation?, scale?, color?, scale_factor?: number", create_procedural_model),
            ("generate_3d_model", "OUTIL PRINCIPAL pour créer tout modèle 3D via ComfyUI + TRELLIS.2. Place un aperçu instantané puis remplace par le vrai GLB. Privilégie par défaut un style anime/manga vibrant inspiré de Blue Protocol: Star Resonance, Wuthering Waves et Genshin Impact (sauf si l'utilisateur demande réaliste).", "prompt: str, name?, position?, rotation?, scale?, color?, use_adapter?: bool", create_3d_object_from_prompt),
            ("generate_3d_from_image", "Reconstruction estimée en relief 2.5D (image base64) : uniquement les pixels visibles, pas de faces cachées.", "image_base64: str, prompt?: str, name?, position?, cols?: int, rows?: int", generate_3d_from_image),
            ("import_3d_model", "Déclare un modèle GLB/GLTF/OBJ importé dans la scène (URL servie localement).", "name: str, model_url: str, position?, rotation?, scale?, color?", import_3d_model),
            ("delete_object", "Supprime un objet 3D (et ses enfants pour un groupe) ; sans nom/id cible la sélection.", "name?: str, id?: int", delete_object),
            ("duplicate_object", "Duplique un objet ou groupe avec un décalage optionnel.", "name?: str, id?: int, offset?: [dx,dy,dz]", duplicate_object),
            ("group_objects", "Regroupe plusieurs objets sous un nouveau groupe.", "names: [str], name?: str", group_objects),
            ("ungroup_objects", "Dissout un groupe en libérant ses enfants.", "name?: str, id?: int", ungroup_object),
            ("set_position", "Place un objet à une position absolue (mètres, X droite, Y haut, Z avant).", "position: [x,y,z], name?: str, id?: int", set_position),
            ("translate_object", "Déplace un objet : delta dx/dy/dz, direction (gauche/droite/haut/bas/avant/arriere) + distance, ou relative_to + relation (a_cote, gauche, droite, au_dessus, dessous, devant, derriere).", "name?, id?, dx?, dy?, dz?, direction?, distance?, relative_to?, relation?, axis?, objects?", translate_object),
            ("set_rotation", "Fixe la rotation absolue d'un objet en degrés XYZ.", "rotation: [rx,ry,rz], name?, id?", set_rotation),
            ("rotate_object", "Rotation relative (mode=relative) ou absolue sur un axe (x/y/z) en degrés.", "name?, id?, axis?: x|y|z, degrees?: number, mode?: relative|absolute, objects?", rotate_object),
            ("set_scale", "Fixe l'échelle absolue d'un objet [sx,sy,sz].", "scale: [sx,sy,sz], name?, id?", set_scale),
            ("scale_object", "Met à l'échelle : facteur global, facteur sur un axe, ou échelle absolue (mode=absolute).", "name?, id?, factor?, axis?: x|y|z, scale?: [sx,sy,sz], mode?: relative|absolute, objects?", scale_object),
            ("set_material", "Modifie couleur, métalness, rugosité, opacité (transparence), émissif d'un objet.", "name?, id?, color?, material?: dict, metalness?: 0..1, roughness?: 0..1, opacity?: 0.05..1, emissive?, emissive_intensity?: 0..5, objects?", set_material),
            ("align_objects", "Aligne plusieurs objets sur un axe, avec espacement régulier optionnel.", "names: [str], axis?: x|y|z, spacing?: number", align_objects),
            ("set_scene_mode", "Change le mode de la scène 3D : lab, ar_cam ou ar_screen.", "mode: lab|ar_cam|ar_screen", set_scene_mode),
            ("undo_scene", "Annule la dernière modification de la scène 3D.", "", undo_scene),
            ("redo_scene", "Rétablit la dernière modification annulée de la scène 3D.", "", redo_scene),
            ("new_scene", "Vide la scène 3D active (nouvelle scène nommée).", "name?: str", new_scene),
            ("save_scene", "Sauvegarde la scène 3D active dans la bibliothèque locale.", "name?: str", save_scene),
            ("load_scene", "Charge une scène 3D sauvegardée par son nom.", "name: str", load_scene),
            ("list_scenes", "Liste les scènes 3D sauvegardées localement.", "", list_scenes),
            ("set_animation", "Anime un ou plusieurs objets 3D : kind=none|rotate|bob|pulse, speed (rad/s), amplitude, axis=x|y|z.", "name?, id?, kind?: none|rotate|bob|pulse, speed?: number, amplitude?: number, axis?: x|y|z, objects?", set_animation),
            ("list_lights", "Liste les lumières de la scène 3D (id, nom, type, couleur, intensité, position, ombres).", "", list_lights),
            ("add_light", "Ajoute une lumière 3D (ambient, directional, point, spot).", "kind?: ambient|directional|point|spot, name?, color?, intensity?: number, position?: [x,y,z], cast_shadow?: bool", add_light),
            ("update_light", "Modifie une lumière 3D existante par id.", "id: int, name?, color?, intensity?: number, position?: [x,y,z], cast_shadow?: bool", update_light),
            ("delete_light", "Supprime une lumière 3D par id.", "id: int", delete_light),
        ]
        for tname, tdesc, tparams, tfn in scene_tools:
            reg.register(tname, tdesc, tparams, tfn)

    # -------------------------------------------------------- outils notes
    if ctx.notes_store is not None:
        notes = ctx.notes_store

        def add_note(content: str, folder: str = "Général", tags: str = "") -> dict:
            text = str(content or "").strip()
            if len(text) < 2:
                raise ToolError("note_vide")
            note_id = notes.add_note(text, folder=folder, tags=tags)
            if ctx.event_cb:
                ctx.event_cb({"type": "notes_updated"})
            return {"ok": True, "id": note_id, "text": text, "folder": folder}

        def list_notes(limit: int = 20, folder: str | None = None, favorite: bool | None = None) -> dict:
            return {"ok": True, "notes": notes.list_notes(max(1, min(int(limit), 100)), folder=folder, favorite=favorite, extended=True)}

        def search_notes(query: str, limit: int = 10) -> dict:
            found = notes.search_notes(query, limit=max(1, min(int(limit), 50)))
            return {"ok": True, "query": query, "notes": found, "count": len(found)}

        def update_note(
            note_id: int,
            content: str | None = None,
            folder: str | None = None,
            tags: str | None = None,
            favorite: bool | None = None,
        ) -> dict:
            updated = notes.update_note(int(note_id), content=content, folder=folder, tags=tags, favorite=favorite)
            if updated is None:
                raise ToolError("note_introuvable")
            if ctx.event_cb:
                ctx.event_cb({"type": "notes_updated"})
            return {"ok": True, "note": updated}

        def delete_note(note_id: int) -> dict:
            if not notes.delete_note(int(note_id)):
                raise ToolError("note_introuvable")
            if ctx.event_cb:
                ctx.event_cb({"type": "notes_updated"})
            return {"ok": True, "deleted": int(note_id)}

        reg.register("add_note", "Ajoute une note locale (contenu, dossier, tags).", "content: str, folder?: str, tags?: str", add_note)
        reg.register("list_notes", "Liste les notes locales (filtres dossier/favori optionnels).", "limit?: int, folder?: str, favorite?: bool", list_notes)
        reg.register("search_notes", "Recherche locale dans les notes (mots, préfixes, classement).", "query: str, limit?: int", search_notes)
        reg.register("update_note", "Modifie une note (contenu, dossier, tags, favori).", "note_id: int, content?: str, folder?: str, tags?: str, favorite?: bool", update_note)
        reg.register("delete_note", "Supprime une note par son id.", "note_id: int", delete_note)

    # ---------------------------------------------- outils skills / apprentissage
    if ctx.skill_store is not None:
        skills = ctx.skill_store

        def list_skills() -> dict:
            return {"ok": True, "skills": skills.list_skills()}

        def read_skill(slug: str) -> dict:
            try:
                return {"ok": True, "skill": skills.get_skill(slug)}
            except Exception as exc:  # noqa: BLE001
                raise ToolError(str(exc)) from exc

        def save_skill(name: str, triggers: str, instructions: str, slug: str | None = None) -> dict:
            try:
                saved = skills.save_skill(name, triggers, instructions, slug=slug)
                if ctx.event_cb:
                    ctx.event_cb({"type": "self_improve_updated"})
                return {"ok": True, "skill": saved}
            except Exception as exc:  # noqa: BLE001
                raise ToolError(str(exc)) from exc

        def remember_skill_rule(slug: str, rule: str) -> dict:
            try:
                updated = skills.append_learned_rule(slug, rule)
                if ctx.event_cb:
                    ctx.event_cb({"type": "self_improve_updated"})
                return {"ok": True, "skill": updated}
            except Exception as exc:  # noqa: BLE001
                raise ToolError(str(exc)) from exc

        reg.register("list_skills", "Liste les skills (SKILL.md) actifs et inactifs.", "", list_skills)
        reg.register("read_skill", "Lit le contenu complet d'un skill par slug.", "slug: str", read_skill)
        reg.register("save_skill", "Crée ou met à jour un skill Markdown (archivé avec rollback).", "name: str, triggers: str, instructions: str, slug?: str", save_skill)
        reg.register("remember_skill_rule", "Ajoute une règle apprise durablement à un skill existant.", "slug: str, rule: str", remember_skill_rule)

    if ctx.routine_store is not None:
        routines = ctx.routine_store

        def save_3d_recipe(name: str, english_prompt: str, scale: float = 1.0, color: str | None = None) -> dict:
            try:
                rec = routines.save_recipe(name, english_prompt, scale=scale, color=color)
                if ctx.event_cb:
                    ctx.event_cb({"type": "self_improve_updated"})
                return {"ok": True, "recipe": rec}
            except Exception as exc:  # noqa: BLE001
                raise ToolError(str(exc)) from exc

        reg.register("save_3d_recipe", "Mémorise une recette 3D gagnante (prompt anglais TRELLIS.2, échelle, couleur).", "name: str, english_prompt: str, scale?: number, color?: str", save_3d_recipe)

    if ctx.voice_lexicon is not None:
        lexicon = ctx.voice_lexicon

        def learn_voice_correction(heard: str, meant: str, vocabulary_word: str | None = None) -> dict:
            try:
                lexicon.set_replacement(heard, meant)
                if vocabulary_word:
                    lexicon.add_word(vocabulary_word)
                if ctx.event_cb:
                    ctx.event_cb({"type": "self_improve_updated"})
                return {"ok": True, "heard": heard, "meant": meant}
            except Exception as exc:  # noqa: BLE001
                raise ToolError(str(exc)) from exc

        reg.register("learn_voice_correction", "Apprend une correction vocale (« entendu » -> « voulu ») pour Whisper.", "heard: str, meant: str, vocabulary_word?: str", learn_voice_correction)

    if ctx.learning is not None:
        learner = ctx.learning

        def record_lesson(trigger_text: str, lesson: str, domain: str | None = None) -> dict:
            try:
                ep = learner.record_episode(trigger_text, lesson, domain=domain, failure_kind="agent_reflection")
                if ctx.event_cb:
                    ctx.event_cb({"type": "self_improve_updated"})
                return {"ok": True, "episode": ep}
            except Exception as exc:  # noqa: BLE001
                raise ToolError(str(exc)) from exc

        reg.register("record_lesson", "Mémorise une leçon anti-récidive pour éviter de refaire la même erreur.", "trigger_text: str, lesson: str, domain?: str", record_lesson)

    def _run_coro_sync(coro):
        import asyncio
        import concurrent.futures

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, coro).result()

    if ctx.web_studio is not None:
        studio = ctx.web_studio

        def design_web_page(prompt: str, project: str | None = None) -> dict:
            try:
                proj = _run_coro_sync(studio.generate_or_improve(prompt, slug=project))
                if ctx.event_cb:
                    ctx.event_cb({"type": "self_improve_updated"})
                return {"ok": True, "project": proj}
            except Exception as exc:  # noqa: BLE001
                raise ToolError(str(exc)) from exc

        reg.register("design_web_page", "Crée ou améliore une page/site web moderne dans le Studio Web sandboxé.", "prompt: str, project?: str", design_web_page)

    if ctx.self_improve is not None:
        si = ctx.self_improve

        def propose_self_improvement(prompt: str, target_files: list[str] | None = None) -> dict:
            try:
                prop = _run_coro_sync(si.propose(prompt, target_files=target_files))
                if ctx.event_cb:
                    ctx.event_cb({"type": "self_improve_updated", "proposal_id": prop.get("id")})
                return {
                    "ok": True,
                    "proposal_id": prop.get("id"),
                    "status": prop.get("status"),
                    "files": prop.get("files"),
                    "note": "Proposition prête dans 04 Évolution ; validation humaine requise.",
                }
            except Exception as exc:  # noqa: BLE001
                raise ToolError(str(exc)) from exc

        reg.register("propose_self_improvement", "Prépare et teste un patch de code en worktree isolé (sans l'appliquer).", "prompt: str, target_files?: [str]", propose_self_improvement)
    return reg
