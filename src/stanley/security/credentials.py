"""Coffre d'identifiants local.

Sous Windows, les secrets sont stockés dans le Gestionnaire d'identifiants
(Windows Credential Manager) via l'API advapi32. Aucun secret n'est écrit dans
les réglages, les journaux ou le dépôt. Un backend mémoire est fourni pour les
tests et les environnements sans coffre système.
"""

from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from typing import Protocol

from ..config import mask_secret


class CredentialError(RuntimeError):
    pass


class CredentialBackend(Protocol):
    def write(self, target: str, username: str, secret: str) -> None: ...
    def read(self, target: str) -> str | None: ...
    def delete(self, target: str) -> None: ...


class MemoryCredentialBackend:
    """Backend mémoire (tests uniquement, rien sur disque)."""

    def __init__(self) -> None:
        self._items: dict[str, str] = {}

    def write(self, target: str, username: str, secret: str) -> None:
        self._items[target] = secret

    def read(self, target: str) -> str | None:
        return self._items.get(target)

    def delete(self, target: str) -> None:
        self._items.pop(target, None)


class WindowsCredentialBackend:
    """Windows Credential Manager (CRED_TYPE_GENERIC, portée utilisateur)."""

    CRED_TYPE_GENERIC = 1
    CRED_PERSIST_LOCAL_MACHINE = 2

    def __init__(self) -> None:
        if os.name != "nt":
            raise CredentialError("gestionnaire_identifiants_windows_uniquement")
        self._advapi = ctypes.WinDLL("advapi32", use_last_error=True)

    def _blob(self, secret: str) -> ctypes.Array:
        data = secret.encode("utf-16-le")
        return (ctypes.c_ubyte * len(data)).from_buffer_copy(data)

    def write(self, target: str, username: str, secret: str) -> None:
        class CREDENTIALW(ctypes.Structure):
            _fields_ = [
                ("Flags", wintypes.DWORD),
                ("Type", wintypes.DWORD),
                ("TargetName", wintypes.LPWSTR),
                ("Comment", wintypes.LPWSTR),
                ("LastWritten", wintypes.FILETIME),
                ("CredentialBlobSize", wintypes.DWORD),
                ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
                ("Persist", wintypes.DWORD),
                ("AttributeCount", wintypes.DWORD),
                ("Attributes", ctypes.c_void_p),
                ("TargetAlias", wintypes.LPWSTR),
                ("UserName", wintypes.LPWSTR),
            ]

        blob = self._blob(secret)
        cred = CREDENTIALW()
        cred.Type = self.CRED_TYPE_GENERIC
        cred.TargetName = target
        cred.UserName = username
        cred.CredentialBlobSize = len(blob)
        cred.CredentialBlob = ctypes.cast(blob, ctypes.POINTER(ctypes.c_ubyte))
        cred.Persist = self.CRED_PERSIST_LOCAL_MACHINE
        self._advapi.CredWriteW.argtypes = [ctypes.POINTER(CREDENTIALW), wintypes.DWORD]
        if not self._advapi.CredWriteW(ctypes.byref(cred), 0):
            raise CredentialError(f"credential_write_failed:{ctypes.get_last_error()}")

    def read(self, target: str) -> str | None:
        class CREDENTIALW(ctypes.Structure):
            _fields_ = [
                ("Flags", wintypes.DWORD),
                ("Type", wintypes.DWORD),
                ("TargetName", wintypes.LPWSTR),
                ("Comment", wintypes.LPWSTR),
                ("LastWritten", wintypes.FILETIME),
                ("CredentialBlobSize", wintypes.DWORD),
                ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)),
                ("Persist", wintypes.DWORD),
                ("AttributeCount", wintypes.DWORD),
                ("Attributes", ctypes.c_void_p),
                ("TargetAlias", wintypes.LPWSTR),
                ("UserName", wintypes.LPWSTR),
            ]

        ptr = ctypes.POINTER(CREDENTIALW)()
        self._advapi.CredReadW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(ctypes.POINTER(CREDENTIALW))
        ]
        if not self._advapi.CredReadW(target, self.CRED_TYPE_GENERIC, 0, ctypes.byref(ptr)):
            err = ctypes.get_last_error()
            if err == 1168:  # ERROR_NOT_FOUND
                return None
            raise CredentialError(f"credential_read_failed:{err}")
        try:
            cred = ptr.contents
            raw = ctypes.string_at(cred.CredentialBlob, cred.CredentialBlobSize)
            return raw.decode("utf-16-le")
        finally:
            self._advapi.CredFree.argtypes = [ctypes.c_void_p]
            self._advapi.CredFree(ptr)

    def delete(self, target: str) -> None:
        self._advapi.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
        if not self._advapi.CredDeleteW(target, self.CRED_TYPE_GENERIC, 0):
            err = ctypes.get_last_error()
            if err != 1168:
                raise CredentialError(f"credential_delete_failed:{err}")


class CredentialVault:
    """Façade stable au-dessus du coffre système ou mémoire."""

    PREFIX = "stanley:"

    def __init__(self, backend: CredentialBackend | None = None) -> None:
        if backend is None:
            try:
                backend = WindowsCredentialBackend()
            except Exception:
                backend = MemoryCredentialBackend()
        self.backend = backend

    def _target(self, name: str) -> str:
        clean = "".join(ch for ch in str(name) if ch.isalnum() or ch in "._-")[:80]
        if not clean:
            raise CredentialError("nom_secret_invalide")
        return self.PREFIX + clean

    def set(self, name: str, secret: str, username: str = "stanley") -> dict[str, object]:
        value = (secret or "").strip()
        if not value:
            raise CredentialError("secret_vide")
        self.backend.write(self._target(name), username, value)
        return {"configured": True, "masked": mask_secret(value), "name": name}

    def get(self, name: str) -> str | None:
        try:
            return self.backend.read(self._target(name))
        except CredentialError:
            return None

    def delete(self, name: str) -> None:
        self.backend.delete(self._target(name))

    def status(self, name: str) -> dict[str, object]:
        value = self.get(name)
        return {"configured": bool(value), "masked": mask_secret(value or ""), "name": name}
