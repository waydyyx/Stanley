"""Analyse structurée de scène par VLM local (Ollama) et détection de changement.

Le modèle doit répondre uniquement un JSON : description naturelle, présence
humaine, objets nommés avec position normalisée (cx, cy), confiance, intérêt.
Le parseur tolère les clichés Markdown et les réponses partielles. Aucune image
n'est écrite sur disque. La signature OpenCV évite d'appeler le VLM à chaque
frame lorsque rien n'a changé ou trop tôt après la dernière analyse.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np
import requests

logger = logging.getLogger("stanley.vision.scene")

DEFAULT_MODEL = "llava:7b"
OLLAMA_URL = "http://127.0.0.1:11434"

SCENE_SYSTEM_PROMPT = (
    "Tu es le module de perception visuelle de Stanley. Tu observes une image "
    "de webcam et tu réponds UNIQUEMENT avec un objet JSON valide, sans texte "
    "autour, sans Markdown. N'invente aucun détail non visible : en cas de doute, "
    "baisse la confiance ou écris que c'est incertain. Les coordonnées cx, cy sont "
    "normalisées entre 0 (gauche/haut) et 1 (droite/bas)."
)

SCENE_USER_PROMPT = (
    "Décris ce que voit la caméra et liste jusqu'à 8 objets visibles. "
    "Réponds exactement au format JSON suivant : "
    '{"description": "1 à 2 phrases naturelles en français", '
    '"person_present": false, '
    '"interesting": false, '
    '"uncertainty": "", '
    '"objects": [{"name": "nom court en français", '
    '"description": "aspect visible", '
    '"location": "zone approximative (ex: bureau à droite)", '
    '"cx": 0.5, "cy": 0.5, "confidence": 0.8, "interesting": false}]}. '
    '"interesting" est vrai pour un objet nouveau, inhabituel ou qui mérite une '
    "remarque. Ignore les éléments banals (mur, sol, plafond) sauf s'ils sont utiles "
    "à la localisation. Ne décris ni toi-même ni le fonctionnement de l'IA."
)


def _clamp01(value: Any, default: float = 0.5) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    if number != number:  # NaN
        return default
    if 0.0 <= number <= 1.0:
        return number
    if 1.0 < number <= 100.0:
        return number / 100.0
    return default


def _flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in {"true", "1", "oui", "yes", "vrai"}


@dataclass
class SceneObject:
    name: str
    description: str = ""
    location: str = ""
    cx: float = 0.5
    cy: float = 0.5
    confidence: float = 0.5
    interesting: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SceneAnalysis:
    description: str = ""
    person_present: bool = False
    objects: list[SceneObject] = field(default_factory=list)
    interesting: bool = False
    uncertainty: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "description": self.description,
            "person_present": self.person_present,
            "objects": [obj.to_dict() for obj in self.objects],
            "interesting": self.interesting,
            "uncertainty": self.uncertainty,
        }


class SceneError(RuntimeError):
    pass


def _extract_json(text: str) -> Any:
    raw = (text or "").strip()
    if not raw:
        return None
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except Exception:
        pass
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch not in "{[":
            continue
        try:
            value, _ = decoder.raw_decode(raw[idx:])
            if isinstance(value, (dict, list)):
                return value
        except Exception:
            continue
    return None


def _guess_center(location: str) -> tuple[float, float]:
    loc = (location or "").lower()
    cx, cy = 0.5, 0.5
    if any(word in loc for word in ("gauche", "left")):
        cx = 0.25
    elif any(word in loc for word in ("droite", "right")):
        cx = 0.75
    if any(word in loc for word in ("haut", "above", "top", "plafond")):
        cy = 0.25
    elif any(word in loc for word in ("bas", "below", "bottom", "sol")):
        cy = 0.75
    return cx, cy


def parse_scene(payload: Any) -> SceneAnalysis:
    """Convertit une réponse JSON (dict ou texte) en ``SceneAnalysis``."""
    data = payload
    if isinstance(data, str):
        data = _extract_json(data)
    if isinstance(data, dict) and "message" in data and "objects" not in data:
        # Réponse brute Ollama /api/chat ou /api/generate.
        message = data.get("message")
        if isinstance(message, dict) and message.get("content"):
            data = _extract_json(str(message["content"]))
        elif data.get("response"):
            data = _extract_json(str(data["response"]))
    if isinstance(data, list):
        data = next((item for item in data if isinstance(item, dict)), {})
    if not isinstance(data, dict):
        return SceneAnalysis()

    description = str(
        data.get("description") or data.get("scene") or data.get("summary") or data.get("resume") or ""
    ).strip()
    person_present = _flag(
        data.get("person_present", data.get("personne", data.get("person", False)))
    )
    interesting = _flag(data.get("interesting", False))
    uncertainty = str(data.get("uncertainty") or data.get("incertitude") or "").strip()
    raw_objects = data.get("objects") or data.get("objets") or []
    if isinstance(raw_objects, dict):
        raw_objects = list(raw_objects.values())
    objects: list[SceneObject] = []
    if isinstance(raw_objects, list):
        for raw in raw_objects[:12]:
            if isinstance(raw, str):
                raw = {"name": raw}
            if not isinstance(raw, dict):
                continue
            name = str(
                raw.get("name") or raw.get("nom") or raw.get("label") or raw.get("objet") or ""
            ).strip()[:80]
            if not name:
                continue
            location = str(raw.get("location") or raw.get("emplacement") or raw.get("position") or "").strip()
            base_cx, base_cy = _guess_center(location)
            if isinstance(raw.get("position"), dict):
                pos = raw["position"]
                base_cx = _clamp01(pos.get("x", pos.get("cx", base_cx)), base_cx)
                base_cy = _clamp01(pos.get("y", pos.get("cy", base_cy)), base_cy)
            cx = _clamp01(raw.get("cx", raw.get("x", base_cx)), base_cx)
            cy = _clamp01(raw.get("cy", raw.get("y", base_cy)), base_cy)
            confidence = _clamp01(raw.get("confidence", raw.get("confiance", 0.55)), 0.55)
            objects.append(
                SceneObject(
                    name=name,
                    description=str(raw.get("description") or raw.get("details") or "").strip(),
                    location=location,
                    cx=cx,
                    cy=cy,
                    confidence=confidence,
                    interesting=_flag(raw.get("interesting", raw.get("interessant", False))),
                )
            )
    if not description and objects:
        description = "Je vois " + ", ".join(obj.name for obj in objects[:4]) + "."
    return SceneAnalysis(
        description=description,
        person_present=person_present,
        objects=objects,
        interesting=interesting,
        uncertainty=uncertainty,
    )


class SceneAnalyzer:
    def __init__(
        self,
        *,
        model: str = DEFAULT_MODEL,
        ollama_url: str = OLLAMA_URL,
        timeout: float = 60.0,
        post: Callable[..., Any] | None = None,
        logger_: logging.Logger | None = None,
    ) -> None:
        self.model = model
        self.ollama_url = ollama_url.rstrip("/")
        self.timeout = float(timeout)
        self._post = post
        self._log = logger_ or logger

    def _encode(self, frame: np.ndarray) -> bytes | None:
        if frame is None or getattr(frame, "size", 0) == 0:
            return None
        ok, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return None
        return jpeg.tobytes()

    def analyze_frame(
        self,
        frame: np.ndarray,
        *,
        pan: float | None = None,
        tilt: float | None = None,
        prompt: str = "",
    ) -> SceneAnalysis:
        jpeg = self._encode(frame)
        if jpeg is None:
            raise SceneError("image_inutilisable")
        b64 = base64.b64encode(jpeg).decode("ascii")
        camera_note = ""
        if pan is not None or tilt is not None:
            camera_note = (
                f" (orientation caméra : pan {float(pan or 0):.0f}°, tilt {float(tilt or 0):.0f}°)"
            )
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": SCENE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (prompt or SCENE_USER_PROMPT) + camera_note,
                    "images": [b64],
                },
            ],
            "options": {"temperature": 0.2},
        }
        url = f"{self.ollama_url}/api/chat"
        try:
            if self._post is not None:
                data = self._post(url, payload, self.timeout)
            else:
                resp = requests.post(url, json=payload, timeout=self.timeout)
                resp.raise_for_status()
                data = resp.json()
        except requests.exceptions.Timeout as exc:
            raise SceneError("delai_depasse") from exc
        except requests.exceptions.ConnectionError as exc:
            raise SceneError(f"ollama_inaccessible:{self.ollama_url}") from exc
        except Exception as exc:
            raise SceneError(f"echec_analyse:{exc}") from exc
        if hasattr(data, "json") and not isinstance(data, dict):
            data = data.json()
        return parse_scene(data)


# --------------------------------------------------------------- changement
SIGNATURE_SIZE = (48, 64)  # largeur, hauteur


def frame_signature(frame: np.ndarray) -> np.ndarray:
    """Empreinte visuelle légère (niveaux de gris floutés) pour détecter un changement."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return np.zeros((SIGNATURE_SIZE[1], SIGNATURE_SIZE[0]), dtype=np.float32)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(gray, SIGNATURE_SIZE, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    return small.astype(np.float32) / 255.0


def signature_distance(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None or a.shape != b.shape:
        return 1.0
    return float(np.mean(np.abs(a - b)))


class SceneChangeDetector:
    def __init__(
        self,
        *,
        threshold: float = 0.035,
        min_interval_s: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.threshold = float(threshold)
        self.min_interval_s = float(min_interval_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._last_sig: np.ndarray | None = None
        self._last_ts: float | None = None

    def should_analyze(self, frame: np.ndarray, *, force: bool = False, now: float | None = None) -> bool:
        sig = frame_signature(frame)
        now_t = self._clock() if now is None else now
        with self._lock:
            if force or self._last_sig is None or self._last_ts is None:
                self._last_sig = sig
                self._last_ts = now_t
                return True
            if now_t - self._last_ts < self.min_interval_s:
                return False
            distance = signature_distance(self._last_sig, sig)
            if distance < self.threshold:
                return False
            self._last_sig = sig
            self._last_ts = now_t
            return True

    def mark(self, frame: np.ndarray, *, now: float | None = None) -> None:
        with self._lock:
            self._last_sig = frame_signature(frame)
            self._last_ts = self._clock() if now is None else now

    def reset(self) -> None:
        with self._lock:
            self._last_sig = None
            self._last_ts = None

    def status(self) -> dict:
        with self._lock:
            return {"has_signature": self._last_sig is not None, "last_ts": self._last_ts}
