"""Contrôleur sémantique du menu gestuel (indépendant de la vision et de l'UI).

- OPEN_PALM_START (menu fermé)  → ouvre le menu
- FIST_START      (menu ouvert) → ferme le menu
- HAND_LOST       (menu ouvert) → ferme le menu (main retirée / perdue)
- PINCH_START     (menu ouvert) → sélectionne l'élément pointé (résolu par l'UI)
"""

from __future__ import annotations

import threading

from .bus import EventBus
from .vision.gestures import GestureEvent


class MenuController:
    def __init__(self, bus: EventBus) -> None:
        self._bus = bus
        self._lock = threading.Lock()
        self.menu_open = False
        self.selections = 0
        self.last_event: str | None = None

    def handle_event(self, ev: GestureEvent) -> str | None:
        with self._lock:
            kind: str | None = None
            reason = ""
            if ev.type == "OPEN_PALM_START" and not self.menu_open:
                self.menu_open = True
                kind, reason = "MENU_OPENED", "open_palm"
            elif ev.type == "FIST_START" and self.menu_open:
                self.menu_open = False
                kind, reason = "MENU_CLOSED", "fist"
            elif ev.type == "HAND_LOST" and self.menu_open:
                self.menu_open = False
                kind, reason = "MENU_CLOSED", "hand_lost"
            elif ev.type == "PINCH_START" and self.menu_open:
                self.selections += 1
                kind, reason = "MENU_SELECT", "pinch"
            if kind is None:
                return None
            self.last_event = kind
            menu_open = self.menu_open
        self._bus.publish(
            {
                "type": "app_event",
                "event": kind,
                "reason": reason,
                "menu_open": menu_open,
                "source": "gesture",
            }
        )
        return kind

    def open(self, reason: str = "ui") -> bool:
        with self._lock:
            if self.menu_open:
                return False
            self.menu_open = True
            self.last_event = "MENU_OPENED"
        self._bus.publish(
            {
                "type": "app_event",
                "event": "MENU_OPENED",
                "reason": reason,
                "menu_open": True,
                "source": "ui",
            }
        )
        return True

    def close(self, reason: str = "ui") -> bool:
        with self._lock:
            if not self.menu_open:
                return False
            self.menu_open = False
            self.last_event = "MENU_CLOSED"
        self._bus.publish(
            {
                "type": "app_event",
                "event": "MENU_CLOSED",
                "reason": reason,
                "menu_open": False,
                "source": "ui",
            }
        )
        return True

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "menu_open": self.menu_open,
                "selections": self.selections,
                "last_event": self.last_event,
            }
