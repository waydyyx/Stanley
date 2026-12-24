"""Pont Blender local Stanley : client HTTP authentifié et addon Blender.

Le pont n'écoute que sur 127.0.0.1. Les commandes sont limitées à une liste
blanche d'opérations ; aucun code Python libre n'est accepté. LAB reste
l'éditeur principal tant que le pont n'est pas validé sur Blender réel.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from ..config import Settings, BlenderSettings, DATA_DIR
from ..security.credentials import CredentialVault
from ..security.journal import ActionJournal

ALLOWED_OPS = (
    "add", "move", "rotate", "scale", "color", "group", "delete", "undo", "export_glb", "ping",
)
_NAME_RE = re.compile(r"^[A-Za-z0-9À-ÿ _.-]{1,64}$")


class BlenderBridgeError(RuntimeError):
    pass


class BlenderBridgeClient:
    def __init__(
        self,
        settings_provider: Callable[[], Settings],
        vault: CredentialVault,
        journal: ActionJournal,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings_provider = settings_provider
        self.vault = vault
        self.journal = journal
        self._client = client

    def _cfg(self) -> BlenderSettings:
        return self.settings_provider().blender

    def _require(self) -> tuple[BlenderSettings, str]:
        cfg = self._cfg()
        if not cfg.enabled:
            raise BlenderBridgeError("pont_blender_desactive")
        if cfg.host not in ("127.0.0.1", "localhost", "::1"):
            raise BlenderBridgeError("hote_local_uniquement")
        token = self.vault.get(cfg.token_name)
        if not token:
            raise BlenderBridgeError("jeton_pont_absent")
        return cfg, token

    def status(self) -> dict[str, Any]:
        cfg = self._cfg()
        return {
            "enabled": cfg.enabled,
            "host": cfg.host,
            "port": cfg.port,
            "token_configured": bool(self.vault.get(cfg.token_name)),
            "allowed_operations": list(ALLOWED_OPS),
            "free_code_allowed": False,
            "lab_primary_editor": True,
        }

    def _post(self, payload: dict[str, Any], *, timeout_s: float | None = None) -> dict[str, Any]:
        cfg, token = self._require()
        op = str(payload.get("op", "")).strip().lower()
        if op not in ALLOWED_OPS:
            raise BlenderBridgeError("operation_blender_non_autorisee")
        body = dict(payload)
        body["op"] = op
        url = f"http://{cfg.host}:{cfg.port}/command"
        headers = {"X-Stanley-Token": token, "Content-Type": "application/json"}
        try:
            if self._client is not None:
                resp = self._client.post(url, json=body, headers=headers, timeout=timeout_s or cfg.timeout_s)
            else:
                with httpx.Client(timeout=timeout_s or cfg.timeout_s) as client:
                    resp = client.post(url, json=body, headers=headers)
            if resp.status_code == 401:
                raise BlenderBridgeError("authentification_pont_refusee")
            if resp.status_code == 404:
                raise BlenderBridgeError("blender_non_connecte")
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise BlenderBridgeError("reponse_pont_invalide")
        except BlenderBridgeError:
            raise
        except Exception as exc:
            raise BlenderBridgeError(f"pont_blender_indisponible:{type(exc).__name__}") from exc
        self.journal.log("blender_bridge", metadata={"op": op, "ok": bool(data.get("ok"))})
        return data

    @staticmethod
    def _check_name(value: Any, label: str) -> str:
        name = str(value or "").strip()
        if not _NAME_RE.match(name):
            raise BlenderBridgeError(f"{label}_invalide")
        return name

    @staticmethod
    def _vec3(value: Any, label: str) -> list[float]:
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise BlenderBridgeError(f"{label}_invalide")
        try:
            return [float(value[0]), float(value[1]), float(value[2])]
        except (TypeError, ValueError) as exc:
            raise BlenderBridgeError(f"{label}_invalide") from exc

    def ping(self) -> dict[str, Any]:
        return self._post({"op": "ping"})

    def add(self, *, kind: str = "cube", name: str, position: Any = None, size: float = 1.0) -> dict[str, Any]:
        clean_kind = (kind or "cube").strip().lower()
        if clean_kind not in ("cube", "sphere", "cylinder", "cone", "torus", "plane"):
            raise BlenderBridgeError("forme_blender_invalide")
        return self._post({
            "op": "add", "kind": clean_kind, "name": self._check_name(name, "nom"),
            "position": self._vec3(position or [0, 0, 0], "position"), "size": float(size),
        })

    def move(self, *, name: str, delta: Any = None, position: Any = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"op": "move", "name": self._check_name(name, "nom")}
        if delta is not None:
            payload["delta"] = self._vec3(delta, "delta")
        if position is not None:
            payload["position"] = self._vec3(position, "position")
        if "delta" not in payload and "position" not in payload:
            raise BlenderBridgeError("position_manquante")
        return self._post(payload)

    def rotate(self, *, name: str, degrees: Any, axis: str = "y") -> dict[str, Any]:
        if axis.lower() not in ("x", "y", "z"):
            raise BlenderBridgeError("axe_invalide")
        try:
            deg = float(degrees)
        except (TypeError, ValueError) as exc:
            raise BlenderBridgeError("angle_invalide") from exc
        return self._post({"op": "rotate", "name": self._check_name(name, "nom"), "degrees": deg, "axis": axis.lower()})

    def scale(self, *, name: str, factor: float) -> dict[str, Any]:
        try:
            fact = float(factor)
        except (TypeError, ValueError) as exc:
            raise BlenderBridgeError("facteur_invalide") from exc
        if fact <= 0 or fact > 100:
            raise BlenderBridgeError("facteur_invalide")
        return self._post({"op": "scale", "name": self._check_name(name, "nom"), "factor": fact})

    def color(self, *, name: str, color: str) -> dict[str, Any]:
        return self._post({"op": "color", "name": self._check_name(name, "nom"), "color": str(color)})

    def group(self, *, names: list[str], name: str) -> dict[str, Any]:
        if not isinstance(names, list) or not names:
            raise BlenderBridgeError("objets_manquants")
        clean = [self._check_name(n, "nom") for n in names[:64]]
        return self._post({"op": "group", "names": clean, "name": self._check_name(name, "nom")})

    def delete(self, *, name: str, confirmed: bool = False) -> dict[str, Any]:
        if not confirmed:
            raise BlenderBridgeError("confirmation_requise:supprimer_objet_blender")
        return self._post({"op": "delete", "name": self._check_name(name, "nom"), "confirmed": True})

    def undo(self) -> dict[str, Any]:
        return self._post({"op": "undo"})

    def export_glb(self, *, name: str, filename: str | None = None, confirmed: bool = False) -> dict[str, Any]:
        if not confirmed:
            raise BlenderBridgeError("confirmation_requise:exporter_glb")
        cfg = self._cfg()
        label = self._check_name(filename or name, "fichier")
        if not label.lower().endswith(".glb"):
            label += ".glb"
        base = DATA_DIR / cfg.export_subdir
        base.mkdir(parents=True, exist_ok=True)
        target = (base / Path(label).name).resolve()
        if target.parent != base.resolve():
            raise BlenderBridgeError("chemin_export_invalide")
        return self._post(
            {"op": "export_glb", "name": self._check_name(name, "nom"), "path": str(target), "confirmed": True},
            timeout_s=max(cfg.timeout_s, 20.0),
        )


def generate_token() -> str:
    import secrets

    return secrets.token_urlsafe(32)
