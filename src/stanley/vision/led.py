"""LED d'état de la webcam : abstraction honnête sur les capacités réelles.

États demandés : normal=vert, suivi=bleu, exploration=violet, erreur=rouge.
L'EMEET PIXY ne propose pas de commande logicielle de couleur : sa LED est
pilotée par le firmware selon son mode matériel (vert normal, bleu tracking
matériel, etc.). Les commandes HID de couleur sont ignorées sur ce modèle.
Par défaut, le contrôleur rapporte donc ``supported=False``, ``applied=False``
et la couleur réellement observée (vert fixe en mode normal firmware) au lieu
de prétendre avoir changé la LED.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable

logger = logging.getLogger("stanley.vision.led")

LED_STATES = ("normal", "follow", "autonomous", "error")
STATE_COLORS = {
    "normal": "green",
    "follow": "blue",
    "autonomous": "purple",
    "error": "red",
}
PIXY_REASON = (
    "EMEET PIXY : la LED est gérée par le firmware (vert en mode normal, bleu "
    "seulement en tracking matériel). Aucune commande de couleur logicielle "
    "n'est disponible sur ce modèle ; couleur réelle inchangée."
)


class LedController:
    def __init__(
        self,
        backend: Callable[[str], bool] | None = None,
        *,
        device_name: str = "EMEET PIXY",
        reason: str | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._device_name = device_name
        self._backend = backend if callable(backend) else None
        self._supported = self._backend is not None
        if self._supported:
            self._reason = "backend LED déclaré par l'intégrateur"
        else:
            self._reason = reason or (PIXY_REASON if "PIXY" in device_name.upper() else "aucun backend LED disponible")
        self._requested_state = "normal"
        self._requested_color = "green"
        self._actual = self._firmware_actual("normal") if not self._supported else "green"
        self._applied = bool(self._supported)
        self._last_error: str | None = None

    @staticmethod
    def _firmware_actual(state: str) -> str:
        # Le firmware PIXY reste en vert fixe tant que le tracking matériel
        # n'est pas activé ; le suivi logiciel ne change pas la LED.
        return "green (firmware normal)"

    def set_state(self, state: str) -> dict:
        if state not in LED_STATES:
            state = "normal"
        color = STATE_COLORS[state]
        with self._lock:
            self._requested_state = state
            self._requested_color = color
            if not self._supported:
                self._applied = False
                self._actual = self._firmware_actual(state)
                result = self._status_locked()
                result["ok"] = True
                return result
            backend = self._backend
        applied = False
        error: str | None = None
        if backend is not None:
            try:
                applied = bool(backend(color))
                if not applied:
                    error = f"backend LED a refusé la couleur {color}"
            except Exception as exc:  # noqa: BLE001
                error = f"backend LED en erreur : {exc}"
        with self._lock:
            self._applied = applied
            self._last_error = error
            if applied:
                self._actual = color
            result = self._status_locked()
            result["ok"] = applied
        if error:
            logger.warning("LED : %s", error)
        return result

    def get_status(self) -> dict:
        with self._lock:
            return self._status_locked()

    def _status_locked(self) -> dict:
        return {
            "supported": self._supported,
            "device": self._device_name,
            "requested_state": self._requested_state,
            "requested_color": self._requested_color,
            "applied": self._applied,
            "actual": self._actual,
            "reason": self._reason,
            "last_error": self._last_error,
        }
