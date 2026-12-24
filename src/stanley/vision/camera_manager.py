"""Gestionnaire centralisé des mouvements caméra et des priorités.

Une seule couche peut piloter les moteurs à la fois. Les priorités (plus petit
nombre = plus prioritaire) :

0. arrêt d'urgence (bloque tout sauf le contrôle manuel explicite) ;
1. contrôle manuel de l'utilisateur (bail court) ;
2. demande explicite de déplacement ;
3. regard contextuel / conversation ;
4. suivi de tête ;
5. exploration autonome.

Un bail plus prioritaire préempte un bail plus bas : les cibles en attente de
la couche précédente sont vidées avant d'empiler la nouvelle. Tous les ordres
restent exécutés par le thread vision via ``service(cap)``.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import IntEnum

from .camera_ptz import CameraController, CameraPosition, Mode, UvcCameraController

logger = logging.getLogger("stanley.vision.camera_manager")


class Priority(IntEnum):
    EMERGENCY = 0
    MANUAL = 1
    EXPLICIT = 2
    CONVERSATION = 3
    FOLLOW = 4
    EXPLORATION = 5


PRIORITY_NAMES = {p.value: p.name.lower() for p in Priority}
DEFAULT_TTL_S = {
    Priority.MANUAL: 1.5,
    Priority.EXPLICIT: 2.5,
    Priority.CONVERSATION: 2.0,
    Priority.FOLLOW: 1.0,
    Priority.EXPLORATION: 1.5,
}


@dataclass
class _Lease:
    owner: str
    priority: Priority
    expires_at: float


class CameraManager:
    """Arbitre unique au-dessus de ``CameraController`` (interface compatible)."""

    def __init__(
        self,
        controller: CameraController | None = None,
        *,
        bus=None,
        clock: Callable[[], float] = time.monotonic,
        manual_hold_s: float = 1.5,
        explicit_hold_s: float = 2.5,
        conversation_hold_s: float = 2.0,
        follow_hold_s: float = 1.0,
        exploration_hold_s: float = 1.5,
    ) -> None:
        self._controller = controller or UvcCameraController()
        self._bus = bus
        self._clock = clock
        self._lock = threading.RLock()
        self._lease: _Lease | None = None
        self._emergency = False
        self._emergency_reason: str | None = None
        self._epoch = 0
        self._ttl = dict(DEFAULT_TTL_S)
        self._ttl[Priority.MANUAL] = max(0.0, float(manual_hold_s))
        self._ttl[Priority.EXPLICIT] = max(0.0, float(explicit_hold_s))
        self._ttl[Priority.CONVERSATION] = max(0.0, float(conversation_hold_s))
        self._ttl[Priority.FOLLOW] = max(0.0, float(follow_hold_s))
        self._ttl[Priority.EXPLORATION] = max(0.0, float(exploration_hold_s))
        self._last_denied: dict | None = None
        self._last_denied_at = 0.0
        self._preemptions = 0

    # ------------------------------------------------------- propriétés déléguées
    @property
    def controller(self) -> CameraController:
        return self._controller

    @property
    def mode(self) -> Mode:
        return self._controller.mode

    @property
    def enabled(self) -> bool:
        return self._controller.enabled

    @property
    def position(self) -> CameraPosition:
        return self._controller.position

    @property
    def pending_count(self) -> int:
        return self._controller.pending_count

    @property
    def orders_sent(self) -> int:
        return self._controller.orders_sent

    @property
    def limits(self) -> dict[str, float]:
        return self._controller.limits

    @property
    def is_emergency(self) -> bool:
        with self._lock:
            return self._emergency

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def set_manual_hold_s(self, seconds: float) -> None:
        with self._lock:
            self._ttl[Priority.MANUAL] = max(0.0, float(seconds))

    # ------------------------------------------------------------ arbitrage
    def _active_lease_locked(self, now: float) -> _Lease | None:
        lease = self._lease
        if lease is not None and now >= lease.expires_at:
            self._lease = None
            return None
        return lease

    def _acquire_locked(self, owner: str, priority: Priority, now: float, ttl_s: float | None) -> tuple[bool, str, bool]:
        """Retourne (accordé, raison, préemption)."""
        if self._emergency and priority > Priority.MANUAL:
            self._last_denied = {"owner": owner, "priority": priority.name, "reason": "arret_urgence"}
            return False, "arret_urgence", False
        active = self._active_lease_locked(now)
        if active is not None:
            if active.priority < priority:
                self._last_denied = {
                    "owner": owner,
                    "priority": priority.name,
                    "reason": f"priorite_superieure:{active.priority.name}:{active.owner}",
                }
                return False, f"priorite_superieure:{active.priority.name}", False
            if active.priority == priority and active.owner != owner:
                self._last_denied = {
                    "owner": owner,
                    "priority": priority.name,
                    "reason": f"conflit_proprietaire:{active.owner}",
                }
                return False, f"conflit_proprietaire:{active.owner}", False
        preempt = active is not None and active.priority > priority
        ttl = self._ttl.get(priority, 1.5) if ttl_s is None else max(0.0, float(ttl_s))
        self._lease = _Lease(owner=owner, priority=priority, expires_at=now + ttl)
        if preempt:
            self._preemptions += 1
        self._last_denied = None
        return True, "ok", preempt

    def acquire(
        self,
        owner: str,
        priority: Priority = Priority.EXPLICIT,
        *,
        ttl_s: float | None = None,
    ) -> dict:
        with self._lock:
            ok, reason, preempt = self._acquire_locked(owner, priority, self._clock(), ttl_s)
        if ok and preempt:
            self._controller.clear_pending()
        return {"ok": ok, "reason": reason, "preempted": preempt, "state": self.state()}

    def release(self, owner: str, priority: Priority | None = None) -> bool:
        with self._lock:
            lease = self._active_lease_locked(self._clock())
            if lease is not None and lease.owner == owner and (priority is None or lease.priority == priority):
                self._lease = None
                return True
        return False

    def release_actor(self, actor_prefix: str) -> bool:
        """Libère le bail détenu par un acteur (ex. ``agent:``) après une action finie.

        Les ordres déjà en file restent exécutés par le thread vision ; seul le
        verrou de priorité est rendu pour permettre l'action suivante.
        """
        with self._lock:
            lease = self._active_lease_locked(self._clock())
            if lease is not None and lease.owner.startswith(actor_prefix):
                self._lease = None
                return True
        return False

    def _default_priority(self) -> Priority:
        mode = self._controller.mode
        if mode == "follow":
            return Priority.FOLLOW
        if mode == "autonomous":
            return Priority.EXPLORATION
        return Priority.MANUAL

    # -------------------------------------------- API outillée (agent / manuel)
    def move(
        self,
        *,
        owner: str,
        priority: Priority,
        pan: float = 0.0,
        tilt: float = 0.0,
        zoom: float | None = None,
        absolute_pan: float | None = None,
        absolute_tilt: float | None = None,
        ttl_s: float | None = None,
    ) -> dict:
        now = self._clock()
        with self._lock:
            ok, reason, preempt = self._acquire_locked(owner, priority, now, ttl_s)
        if not ok:
            return {"ok": False, "reason": reason, "position": asdict(self.position)}
        if preempt:
            self._controller.clear_pending()
        if absolute_pan is not None or absolute_tilt is not None:
            self._controller.move_to(absolute_pan, absolute_tilt)
        else:
            if pan:
                self._controller.move_pan(float(pan))
            if tilt:
                self._controller.move_tilt(float(tilt))
        if zoom is not None:
            self._controller.set_zoom(float(zoom))
        self._publish({"event": "move", "owner": owner, "priority": priority.name.lower(), "preempted": preempt})
        return {
            "ok": True,
            "reason": "ok",
            "preempted": preempt,
            "position": asdict(self.position),
        }

    def move_manual(self, pan: float = 0.0, tilt: float = 0.0, zoom: float | None = None) -> dict:
        return self.move(owner="user:manual", priority=Priority.MANUAL, pan=pan, tilt=tilt, zoom=zoom)

    def home(
        self,
        *,
        owner: str = "system:home",
        priority: Priority | None = None,
        ttl_s: float | None = None,
    ) -> dict:
        prio = priority if priority is not None else self._default_priority()
        now = self._clock()
        with self._lock:
            ok, reason, preempt = self._acquire_locked(owner, prio, now, ttl_s)
        if not ok:
            return {"ok": False, "reason": reason, "position": asdict(self.position)}
        if preempt:
            self._controller.clear_pending()
        self._controller.home()
        self._publish({"event": "home", "owner": owner, "priority": prio.name.lower()})
        return {"ok": True, "reason": "ok", "position": asdict(self.position)}

    def manual_home(self) -> dict:
        return self.home(owner="user:manual", priority=Priority.MANUAL)

    def set_zoom(
        self,
        level: float,
        *,
        owner: str = "agent:zoom",
        priority: Priority = Priority.EXPLICIT,
    ) -> dict:
        now = self._clock()
        with self._lock:
            ok, reason, preempt = self._acquire_locked(owner, priority, now, None)
        if not ok:
            return {"ok": False, "reason": reason, "position": asdict(self.position)}
        if preempt:
            self._controller.clear_pending()
        self._controller.set_zoom(float(level))
        return {"ok": True, "reason": "ok", "position": asdict(self.position)}

    # -------------------------------------- interface CameraController (bare)
    def set_mode(self, mode: Mode) -> None:
        self._controller.set_mode(mode)
        self._publish({"event": "mode", "mode": mode})

    def set_enabled(self, value: bool) -> None:
        self._controller.set_enabled(value)
        self._publish({"event": "enabled", "enabled": bool(value)})

    def move_to(self, pan: float | None = None, tilt: float | None = None) -> None:
        self.move(owner="system:move_to", priority=self._default_priority(), absolute_pan=pan, absolute_tilt=tilt)

    def move_pan(self, delta: float) -> None:
        self.move(owner="system:move_pan", priority=self._default_priority(), pan=delta)

    def move_tilt(self, delta: float) -> None:
        self.move(owner="system:move_tilt", priority=self._default_priority(), tilt=delta)

    def service(self, cap: object | None, now: float | None = None) -> bool:
        return self._controller.service(cap, now=now)

    def clear_pending(self) -> None:
        self._controller.clear_pending()

    # ------------------------------------------------------- arrêt d'urgence
    def emergency_stop(self, reason: str = "user") -> dict:
        with self._lock:
            self._emergency = True
            self._emergency_reason = reason
            self._lease = None
            self._epoch += 1
            state = self._state_locked()
        self._controller.clear_pending()
        self._publish({"event": "emergency_stop", "emergency": True, "reason": reason})
        return state

    def resume(self, actor: str = "user") -> dict:
        with self._lock:
            self._emergency = False
            self._emergency_reason = None
            self._lease = None
            self._epoch += 1
            state = self._state_locked()
        self._controller.clear_pending()
        self._publish({"event": "resume", "emergency": False, "actor": actor})
        return state

    # ------------------------------------------------------------- état / bus
    def state(self) -> dict:
        with self._lock:
            return self._state_locked()

    def _state_locked(self) -> dict:
        now = self._clock()
        lease = self._active_lease_locked(now)
        return {
            "emergency": self._emergency,
            "emergency_reason": self._emergency_reason,
            "epoch": self._epoch,
            "owner": lease.owner if lease else None,
            "priority": lease.priority.name.lower() if lease else None,
            "lease_remaining_s": round(max(0.0, lease.expires_at - now), 2) if lease else 0.0,
            "preemptions": self._preemptions,
            "last_denied": dict(self._last_denied) if self._last_denied else None,
            "mode": self._controller.mode,
            "enabled": self._controller.enabled,
            "position": asdict(self.position),
        }

    def _publish(self, extra: dict) -> None:
        if self._bus is None:
            return
        payload = {"type": "camera_state", **self.state(), **extra}
        try:
            self._bus.publish(payload)
        except Exception:
            logger.debug("Publication camera_state impossible", exc_info=True)
