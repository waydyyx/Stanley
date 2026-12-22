"""Machine d'états des gestes : confirmation temporelle, hystérésis, anti-rebond.

Entrées : une HandFeatures par frame (ou None) + horodatage en ms.
Sorties : événements stables (START/END) + instantané pour le diagnostic.

Gestes gérés :
- OPEN_PALM : main ouverte, paume face caméra (>= 4 doigts étendus, pas de pinchement)
- FIST      : poing fermé (<= 1 doigt étendu parmi index..auriculaire)
- PINCH     : pouce et index joints, hystérésis enter/exit, >= 2 doigts étendus
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from ..config import GestureSettings
from .features import HandFeatures


@dataclass
class GestureEvent:
    type: str  # HAND_PRESENT, HAND_LOST, OPEN_PALM_START/END, FIST_START/END, PINCH_START/END
    ts: int
    gesture: str | None = None
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"type": self.type, "ts": self.ts, "gesture": self.gesture, "data": self.data}


@dataclass
class GestureSnapshot:
    ts: int = 0
    hand_present: bool = False
    handedness: str = "-"
    confidence: float = 0.0
    extended: list[bool] = field(default_factory=lambda: [False] * 5)
    finger_count: int = 0
    pinch_ratio: float = 1.0
    pinch_raw: bool = False
    open_raw: bool = False
    fist_raw: bool = False
    palm_facing: bool = False
    open_active: bool = False
    fist_active: bool = False
    pinch_active: bool = False
    pointer: tuple[float, float] = (0.5, 0.5)
    hand_size: float = 0.0
    events: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "ts": self.ts,
            "hand_present": self.hand_present,
            "handedness": self.handedness,
            "confidence": round(self.confidence, 3),
            "extended": self.extended,
            "finger_count": self.finger_count,
            "pinch_ratio": round(self.pinch_ratio, 4),
            "pinch_raw": self.pinch_raw,
            "open_raw": self.open_raw,
            "fist_raw": self.fist_raw,
            "palm_facing": self.palm_facing,
            "open_active": self.open_active,
            "fist_active": self.fist_active,
            "pinch_active": self.pinch_active,
            "pointer": [round(self.pointer[0], 4), round(self.pointer[1], 4)],
            "hand_size": round(self.hand_size, 4),
            "events": list(self.events),
        }
        return d


class ConfirmationFilter:
    """Valide un signal bruité : fraction de frames vraies dans une fenêtre glissante
    + durée minimale (dwell). Relâchement quand la fraction retombe sous le seuil."""

    def __init__(
        self,
        window_frames: int,
        enter_fraction: float,
        exit_fraction: float,
        dwell_ms: int,
    ) -> None:
        self.window_frames = max(1, int(window_frames))
        self.enter_fraction = float(enter_fraction)
        self.exit_fraction = float(exit_fraction)
        self.dwell_ms = int(dwell_ms)
        self._window: deque[bool] = deque(maxlen=self.window_frames)
        self._raise_since: int | None = None
        self.active = False

    def reset(self) -> None:
        self._window.clear()
        self._raise_since = None
        self.active = False

    @property
    def fraction(self) -> float:
        return (sum(self._window) / len(self._window)) if self._window else 0.0

    def update(self, value: bool, ts_ms: int) -> tuple[bool, bool, bool]:
        """Retourne (actif, vient_de_s_activer, vient_de_se_relacher)."""
        self._window.append(bool(value))
        frac = self.fraction
        started = ended = False
        if not self.active:
            if frac >= self.enter_fraction:
                if self._raise_since is None:
                    self._raise_since = ts_ms
                if ts_ms - self._raise_since >= self.dwell_ms:
                    self.active = True
                    started = True
                    self._raise_since = None
            else:
                self._raise_since = None
        else:
            if frac < self.exit_fraction:
                self.active = False
                ended = True
                self._raise_since = None
        return self.active, started, ended


class GestureEngine:
    """Fusionne les features frame par frame et émet les événements stables."""

    def __init__(self, cfg: GestureSettings) -> None:
        self.cfg = cfg
        self._open = ConfirmationFilter(
            cfg.window_frames, cfg.enter_fraction, cfg.exit_fraction, cfg.open_confirm_ms
        )
        self._fist = ConfirmationFilter(
            cfg.window_frames, cfg.enter_fraction, cfg.exit_fraction, cfg.fist_confirm_ms
        )
        self._pinch = ConfirmationFilter(
            cfg.pinch_window_frames,
            cfg.pinch_enter_fraction,
            cfg.pinch_exit_fraction,
            cfg.pinch_confirm_ms,
        )
        self._pinch_hyst = False
        self._hand_tracking = False
        self._last_hand_ts: int | None = None
        self._last_start_ts: dict[str, int] = {}
        self._snapshot = GestureSnapshot()

    def reset(self) -> None:
        self._open.reset()
        self._fist.reset()
        self._pinch.reset()
        self._pinch_hyst = False
        self._hand_tracking = False
        self._last_hand_ts = None
        self._snapshot = GestureSnapshot()

    def _start(self, gesture: str, ts: int, emit: list[GestureEvent], ratio: float) -> None:
        """Émet un START. L'anti-rebond vient du filtre (relâchement puis nouvelle
        confirmation complète) ; le cooldown sert de garde-fou supplémentaire."""
        last = self._last_start_ts.get(gesture)
        self._last_start_ts[gesture] = ts
        emit.append(
            GestureEvent(
                f"{gesture}_START",
                ts,
                gesture.lower(),
                {"pinch_ratio": ratio, "since_last_ms": None if last is None else ts - last},
            )
        )

    def update(self, features: HandFeatures | None, ts_ms: int) -> list[GestureEvent]:
        cfg = self.cfg
        events: list[GestureEvent] = []
        present = features is not None and features.present

        if present:
            assert features is not None
            self._last_hand_ts = ts_ms
            if not self._hand_tracking:
                self._hand_tracking = True
                events.append(GestureEvent("HAND_PRESENT", ts_ms))
            ratio = features.pinch_ratio
            count = features.finger_count

            # Hystérésis du pincement (entrée < enter, sortie > exit)
            if count < 2:
                self._pinch_hyst = False
            elif self._pinch_hyst:
                if ratio > cfg.pinch_exit_ratio:
                    self._pinch_hyst = False
            elif ratio < cfg.pinch_enter_ratio:
                self._pinch_hyst = True
            pinch_raw = self._pinch_hyst and count >= 2

            open_raw = (
                count >= cfg.min_open_fingers
                and (features.palm_facing or not cfg.require_palm_facing)
                and ratio > cfg.pinch_exit_ratio
            )
            fist_raw = count <= 1
        else:
            features = None
            ratio = self._snapshot.pinch_ratio
            self._pinch_hyst = False
            pinch_raw = open_raw = fist_raw = False
            if (
                self._hand_tracking
                and self._last_hand_ts is not None
                and ts_ms - self._last_hand_ts >= cfg.hand_lost_close_ms
            ):
                self._hand_tracking = False
                events.append(GestureEvent("HAND_LOST", ts_ms))

        # Filtres de confirmation temporelle
        _, open_started, open_ended = self._open.update(open_raw, ts_ms)
        _, fist_started, fist_ended = self._fist.update(fist_raw, ts_ms)
        _, pinch_started, pinch_ended = self._pinch.update(pinch_raw, ts_ms)

        # Anti-rebond sur les fins aussi : on aligne l'état sur les événements émis
        if open_started:
            self._start("OPEN_PALM", ts_ms, events, ratio)
        if open_ended:
            events.append(GestureEvent("OPEN_PALM_END", ts_ms, "open_palm", {"pinch_ratio": ratio}))
        if fist_started:
            self._start("FIST", ts_ms, events, ratio)
        if fist_ended:
            events.append(GestureEvent("FIST_END", ts_ms, "fist", {"pinch_ratio": ratio}))
        if pinch_started:
            self._start("PINCH", ts_ms, events, ratio)
        if pinch_ended:
            events.append(GestureEvent("PINCH_END", ts_ms, "pinch", {"pinch_ratio": ratio}))

        # Instantané de diagnostic
        snap = GestureSnapshot(
            ts=ts_ms,
            hand_present=present,
            pinch_ratio=ratio,
            pinch_raw=pinch_raw,
            open_raw=open_raw,
            fist_raw=fist_raw,
            open_active=self._open.active,
            fist_active=self._fist.active,
            pinch_active=self._pinch.active,
            events=[e.type for e in events],
        )
        if features is not None:
            snap.handedness = features.handedness
            snap.confidence = features.confidence
            snap.extended = list(features.extended)
            snap.finger_count = features.finger_count
            snap.palm_facing = features.palm_facing
            snap.pointer = features.pointer
            snap.hand_size = features.hand_size
        else:
            snap.pointer = self._snapshot.pointer
            snap.extended = [False] * 5
        self._snapshot = snap
        return events

    @property
    def snapshot(self) -> GestureSnapshot:
        return self._snapshot
