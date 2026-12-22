"""Tests du contrôleur de menu (sémantique des gestes)."""

from __future__ import annotations

from stanley.bus import EventBus
from stanley.controller import MenuController
from stanley.vision.gestures import GestureEvent


def ev(kind: str, ts: int = 0) -> GestureEvent:
    return GestureEvent(kind, ts)


def test_cycle_ouverture_pincement_fermeture_poing():
    bus = EventBus()
    menu = MenuController(bus)
    assert menu.handle_event(ev("OPEN_PALM_START")) == "MENU_OPENED"
    assert menu.menu_open is True
    # Main ouverte répétée : ignorée (déjà ouvert)
    assert menu.handle_event(ev("OPEN_PALM_START")) is None
    # Pincement pendant que le menu est ouvert => sélection
    assert menu.handle_event(ev("PINCH_START")) == "MENU_SELECT"
    assert menu.selections == 1
    # Poing => fermeture
    assert menu.handle_event(ev("FIST_START")) == "MENU_CLOSED"
    assert menu.menu_open is False
    # Pincement menu fermé : ignoré
    assert menu.handle_event(ev("PINCH_START")) is None
    assert menu.selections == 1
    events = [e["event"] for e in bus.recent(10) if e.get("type") == "app_event"]
    assert events == ["MENU_OPENED", "MENU_SELECT", "MENU_CLOSED"]


def test_main_perdue_ferme_le_menu():
    menu = MenuController(EventBus())
    menu.handle_event(ev("OPEN_PALM_START"))
    assert menu.handle_event(ev("HAND_LOST")) == "MENU_CLOSED"
    assert menu.menu_open is False


def test_main_perdue_menu_ferme_ignore():
    menu = MenuController(EventBus())
    assert menu.handle_event(ev("HAND_LOST")) is None
