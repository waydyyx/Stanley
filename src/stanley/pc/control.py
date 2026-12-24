"""Contrôle PC limité à une liste blanche : applications, sites, volume et fenêtres.

Aucune commande shell libre : seuls les exécutables et sites configurés sont
acceptés. Les actions sensibles exigent une confirmation explicite.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import time
import webbrowser
from typing import Any, Callable

from ..config import PCSettings, Settings
from ..security.journal import ActionJournal


class PCControlError(RuntimeError):
    pass


class PCControlService:
    def __init__(
        self,
        settings_provider: Callable[[], Settings],
        journal: ActionJournal,
        *,
        launcher: Callable[[str], Any] | None = None,
        opener: Callable[[str], Any] | None = None,
        volume_sender: Callable[[int], None] | None = None,
    ) -> None:
        self.settings_provider = settings_provider
        self.journal = journal
        self._launcher = launcher
        self._opener = opener
        self._volume_sender = volume_sender

    def _cfg(self) -> PCSettings:
        return self.settings_provider().pc

    def _require(self) -> PCSettings:
        cfg = self._cfg()
        if not cfg.enabled:
            raise PCControlError("controle_pc_desactive")
        return cfg

    def _confirm(self, confirmed: bool, action: str) -> None:
        cfg = self._cfg()
        if cfg.require_confirmation and not confirmed:
            raise PCControlError(f"confirmation_requise:{action}")

    def status(self) -> dict[str, Any]:
        cfg = self._cfg()
        return {
            "enabled": cfg.enabled,
            "allowed_apps": sorted(cfg.allowed_apps),
            "allowed_sites": list(cfg.allowed_sites),
            "volume_step": cfg.volume_step,
            "confirmation_required": cfg.require_confirmation,
            "shell_free": True,
        }

    def open_app(self, name: str, *, confirmed: bool = False) -> dict[str, Any]:
        cfg = self._require()
        key = (name or "").strip().lower()
        exe = cfg.allowed_apps.get(key)
        if not exe:
            raise PCControlError("application_non_autorisee")
        self._confirm(confirmed, "ouvrir_application")
        try:
            if self._launcher is not None:
                self._launcher(exe)
            else:
                os.startfile(exe)  # type: ignore[attr-defined]
        except Exception as exc:
            raise PCControlError(f"ouverture_application_echouee:{type(exc).__name__}") from exc
        self.journal.log("pc_open_app", metadata={"app": key})
        return {"ok": True, "app": key, "executable": exe, "confirmed": bool(confirmed)}

    def open_site(self, url: str, *, confirmed: bool = False) -> dict[str, Any]:
        cfg = self._require()
        target = (url or "").strip().rstrip("/")
        allowed = {u.strip().rstrip("/") for u in cfg.allowed_sites if u.strip()}
        if target not in allowed:
            raise PCControlError("site_non_autorise")
        self._confirm(confirmed, "ouvrir_site")
        try:
            if self._opener is not None:
                self._opener(target)
            else:
                webbrowser.open(target)
        except Exception as exc:
            raise PCControlError(f"ouverture_site_echouee:{type(exc).__name__}") from exc
        self.journal.log("pc_open_site", metadata={"site": target[:120]})
        return {"ok": True, "url": target, "confirmed": bool(confirmed)}

    def change_volume(self, direction: str, *, steps: int = 1, confirmed: bool = False) -> dict[str, Any]:
        cfg = self._require()
        direction = (direction or "").strip().lower()
        if direction not in ("up", "down", "mute"):
            raise PCControlError("direction_volume_invalide")
        self._confirm(confirmed, "changer_volume")
        presses = max(1, min(10, int(steps))) * (1 if direction != "down" else 1)
        vk = 0xAF if direction == "up" else (0xAE if direction == "down" else 0xAD)
        try:
            sender = self._volume_sender or _send_vk
            for _ in range(presses):
                sender(vk)
        except Exception as exc:
            raise PCControlError(f"volume_indisponible:{type(exc).__name__}") from exc
        self.journal.log("pc_volume", metadata={"direction": direction, "steps": presses})
        return {"ok": True, "direction": direction, "steps": presses, "confirmed": bool(confirmed)}

    def list_windows(self) -> dict[str, Any]:
        self._require()
        try:
            windows = _enum_windows() if self._launcher is None else []
        except Exception as exc:
            raise PCControlError(f"fenetres_indisponibles:{type(exc).__name__}") from exc
        return {"ok": True, "windows": windows[:50], "count": len(windows)}

    def focus_window(self, title: str, *, confirmed: bool = False) -> dict[str, Any]:
        self._require()
        needle = (title or "").strip().lower()
        if not needle:
            raise PCControlError("titre_fenetre_manquant")
        self._confirm(confirmed, "activer_fenetre")
        try:
            windows = _enum_windows()
        except Exception as exc:
            raise PCControlError(f"fenetres_indisponibles:{type(exc).__name__}") from exc
        match = next((w for w in windows if needle in w["title"].lower()), None)
        if not match:
            raise PCControlError("fenetre_introuvable")
        try:
            _focus_hwnd(match["hwnd"])
        except Exception as exc:
            raise PCControlError(f"activation_fenetre_echouee:{type(exc).__name__}") from exc
        self.journal.log("pc_focus_window", metadata={"count": 1})
        return {"ok": True, "window": {"title": match["title"], "app": match["app"]}}


def _send_vk(vk: int) -> None:
    if os.name != "nt":
        raise OSError("windows_uniquement")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.keybd_event(vk, 0, 0, 0)
    time.sleep(0.02)
    user32.keybd_event(vk, 0, 2, 0)


def _enum_windows() -> list[dict[str, Any]]:
    if os.name != "nt":
        return []
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    result: list[dict[str, Any]] = []

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def callback(hwnd, _lparam):  # type: ignore[no-untyped-def]
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, len(buf))
        if buf.value.strip():
            result.append({"hwnd": int(hwnd), "title": buf.value.strip()[:200], "app": ""})
        return True

    user32.EnumWindows(callback, 0)
    return result


def _focus_hwnd(hwnd: int) -> None:
    if os.name != "nt":
        raise OSError("windows_uniquement")
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.ShowWindow(hwnd, 9)
    user32.SetForegroundWindow(hwnd)
