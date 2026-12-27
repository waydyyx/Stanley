"""Moteur de scène 3D partagé par LAB, AR CAM et AR SCREEN.

Source de vérité unique côté Python : les outils de l'agent, l'API REST et
l'interface Three.js manipulent tous le même document. Les transformations
sont mathématiquement explicites :

- unités : mètres (échelle arbitraire de travail) ;
- axes monde : +X = droite, +Y = haut, +Z = vers l'avant/la caméra ;
- rotations : angles d'Euler en degrés autour de X, Y puis Z (ordre Three.js) ;
- échelle : multiplicateurs appliqués aux dimensions de base ``size``.

Aucune image n'est stockée ici : uniquement des données de scène JSON.
"""

from __future__ import annotations

import copy
import json
import math
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .models import build_detailed_template, build_extra_details, validate_model_definition

PRIMITIVES = ("box", "sphere", "cylinder", "cone", "plane", "torus")
MODES = ("lab", "ar_cam", "ar_screen")
LIGHT_KINDS = ("ambient", "directional", "point", "spot")
MAX_LIGHTS = 12
ANIMATION_KINDS = ("none", "rotate", "bob", "pulse")
DEFAULT_LIGHTS = (
    {"id": 1, "name": "Ambiante", "kind": "ambient", "color": "#ffffff", "intensity": 0.4, "position": [0.0, 0.0, 0.0], "cast_shadow": False},
    {"id": 2, "name": "Principale", "kind": "directional", "color": "#ffffff", "intensity": 0.9, "position": [3.0, 6.0, 3.0], "cast_shadow": True},
)
MAX_OBJECTS = 500
MAX_HISTORY = 60
COLOR_NAMES = {
    "rouge": "#ff3b30",
    "vert": "#34c759",
    "bleu": "#0a84ff",
    "jaune": "#ffd60a",
    "orange": "#ff9f0a",
    "violet": "#af52de",
    "rose": "#ff69b4",
    "blanc": "#f5f5f7",
    "noir": "#111318",
    "gris": "#8e8e93",
    "marron": "#8b5a2b",
    "cyan": "#3fe3ff",
    "turquoise": "#40e0d0",
    "or": "#d4af37",
    "argent": "#c0c0c0",
}

KIND_SYNONYMS = {
    "box": {"box", "cube", "boite", "caisse", "pave", "parallelepipede"},
    "sphere": {"sphere", "boule", "ballon", "globe"},
    "cylinder": {"cylinder", "cylindre", "tube", "poteau", "colonne"},
    "cone": {"cone", "pointe", "cornet"},
    "plane": {"plane", "plan", "sol", "plateau"},
    "torus": {"torus", "tore", "anneau", "donut"},
    "group": {"group", "groupe", "ensemble"},
    "imported": {"imported", "importe", "modele", "model", "fichier", "glb", "obj"},
}
TEMPLATE_SYNONYMS = {
    "village": {"village", "hameau", "bourg", "ville"},
    "foret": {"foret", "forest", "bosquet", "jungle"},
    "montagne": {"montagne", "montagnes", "mountain", "massif", "colline", "volcan"},
    "robot": {"robot", "automate"},
    "maison": {"maison", "house"},
    "piscine": {"piscine", "pool"},
    "chaise": {"chaise", "chair", "siege"},
    "table": {"table", "bureau"},
    "arbre": {"arbre", "tree"},
}
_REF_FILLERS = {
    "le", "la", "les", "un", "une", "des", "de", "du", "d", "l", "objet",
    "objets", "celui", "celle", "ce", "cette", "qui", "est", "au", "aux",
    "mon", "ma", "mes", "ton", "ta", "tes", "son", "sa", "ses",
}


class Scene3DError(RuntimeError):
    """Erreur métier validée, renvoyée telle quelle à l'agent ou à l'API."""


def _norm(value: Any) -> str:
    raw = unicodedata.normalize("NFKD", str(value or "").lower())
    raw = "".join(ch for ch in raw if not unicodedata.combining(ch))
    raw = re.sub(r"[^a-z0-9]+", " ", raw)
    return re.sub(r"\s+", " ", raw).strip()


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _finite(value: Any, label: str) -> float:
    try:
        out = float(value)
    except Exception as exc:  # noqa: BLE001
        raise Scene3DError(f"{label}_invalide") from exc
    if not math.isfinite(out):
        raise Scene3DError(f"{label}_non_fini")
    return out


def _vec3(value: Any, label: str = "vecteur", default: list[float] | None = None) -> list[float]:
    if value is None:
        if default is None:
            raise Scene3DError(f"{label}_manquant")
        return list(default)
    if isinstance(value, dict):
        raw = [value.get("x", 0.0), value.get("y", 0.0), value.get("z", 0.0)]
    elif isinstance(value, (list, tuple)) and len(value) == 3:
        raw = list(value)
    else:
        raise Scene3DError(f"{label}_doit_avoir_3_composantes")
    out = [_finite(v, label) for v in raw]
    return out


def _color(value: Any, default: str = "#c5c24d") -> str:
    if value is None:
        return default
    raw = _norm(value)
    if not raw:
        return default
    if raw in COLOR_NAMES:
        return COLOR_NAMES[raw]
    text = str(value).strip()
    if text.startswith("#") and len(text) in (4, 7):
        try:
            if len(text) == 4:
                text = "#" + "".join(ch * 2 for ch in text[1:])
            int(text[1:], 16)
            return text.lower()
        except ValueError as exc:
            raise Scene3DError("couleur_invalide") from exc
    raise Scene3DError("couleur_invalide")


def _now_ms() -> int:
    return int(time.time() * 1000)


def _default_lights() -> list[dict[str, Any]]:
    return copy.deepcopy(list(DEFAULT_LIGHTS))


def _normalize_animation(raw: Any, base: dict[str, Any] | None = None) -> dict[str, Any]:
    cur = dict(base) if isinstance(base, dict) else {"kind": "none", "speed": 1.0, "amplitude": 0.25, "axis": "y"}
    if not isinstance(raw, dict):
        return cur
    if "kind" in raw and raw["kind"] is not None:
        kind = str(raw["kind"]).strip().lower()
        if kind not in ANIMATION_KINDS:
            raise Scene3DError(f"animation_invalide:{kind}")
        cur["kind"] = kind
    if "axis" in raw and raw["axis"] is not None:
        axis = str(raw["axis"]).strip().lower()
        if axis not in ("x", "y", "z"):
            raise Scene3DError(f"axe_animation_invalide:{axis}")
        cur["axis"] = axis
    if "speed" in raw and raw["speed"] is not None:
        cur["speed"] = round(max(0.05, min(20.0, _finite(raw["speed"], "speed"))), 4)
    if "amplitude" in raw and raw["amplitude"] is not None:
        cur["amplitude"] = round(max(0.0, min(10.0, _finite(raw["amplitude"], "amplitude"))), 4)
    return cur


def _normalize_light(item: dict[str, Any], lid: int) -> dict[str, Any]:
    kind = str(item.get("kind", "point")).strip().lower()
    if kind not in LIGHT_KINDS:
        raise Scene3DError(f"lumiere_invalide:{kind}")
    pos = _vec3(item.get("position"), "position", [2.0, 4.0, 2.0] if kind != "ambient" else [0.0, 0.0, 0.0])
    _validate_position(pos)
    return {
        "id": lid,
        "name": str(item.get("name") or f"{kind}_{lid}").strip()[:80],
        "kind": kind,
        "color": _color(item.get("color"), "#ffffff"),
        "intensity": round(max(0.0, min(20.0, _finite(item.get("intensity", 1.0), "intensity"))), 4),
        "position": pos,
        "cast_shadow": bool(item.get("cast_shadow", False)) and kind in ("directional", "point", "spot"),
    }


class SceneStore:
    """Document 3D actif + historique undo/redo + validation des opérations."""

    def __init__(self, *, event_cb: Callable[[dict], None] | None = None) -> None:
        self._lock = threading.RLock()
        self._event_cb = event_cb
        self._objects: list[dict[str, Any]] = []
        self._lights: list[dict[str, Any]] = _default_lights()
        self._next_light_id = len(self._lights) + 1
        self._selected_id: int | None = None
        self._next_id = 1
        self._undo: list[dict[str, Any]] = []
        self._redo: list[dict[str, Any]] = []
        self._scene_name = "scene"
        self._mode = "lab"
        self._revision = 0
        self._last_operation: str | None = None

    # ------------------------------------------------------------- événements
    def set_event_cb(self, callback: Callable[[dict], None] | None) -> None:
        with self._lock:
            self._event_cb = callback

    def _emit(self) -> None:
        callback = self._event_cb
        if callback is None:
            return
        try:
            callback({"type": "scene3d_updated", **self.state()})
        except Exception:
            pass

    # ------------------------------------------------------------- état / docs
    def state(self) -> dict[str, Any]:
        with self._lock:
            return {
                "scene": self._scene_name,
                "mode": self._mode,
                "selected_id": self._selected_id,
                "objects": copy.deepcopy(self._objects),
                "lights": copy.deepcopy(self._lights),
                "revision": self._revision,
                "can_undo": bool(self._undo),
                "can_redo": bool(self._redo),
                "history": len(self._undo),
                "last_operation": self._last_operation,
                "updated_at": _now_iso(),
            }

    def export_document(self) -> dict[str, Any]:
        with self._lock:
            return {
                "format": "stanley-scene3d",
                "version": 1,
                "scene": self._scene_name,
                "mode": self._mode,
                "selected_id": self._selected_id,
                "next_id": self._next_id,
                "next_light_id": self._next_light_id,
                "objects": copy.deepcopy(self._objects),
                "lights": copy.deepcopy(self._lights),
            }

    def load_document(self, doc: dict[str, Any], *, scene_name: str | None = None) -> dict[str, Any]:
        if not isinstance(doc, dict):
            raise Scene3DError("document_invalide")
        objects = doc.get("objects")
        if not isinstance(objects, list):
            raise Scene3DError("document_sans_objets")
        normalized: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        max_id = 0
        for item in objects[:MAX_OBJECTS]:
            if not isinstance(item, dict):
                continue
            try:
                kind = str(item.get("kind", "box"))
                if kind not in PRIMITIVES and kind not in ("imported", "group"):
                    continue
                oid = int(item.get("id", 0) or 0)
                if oid <= 0 or oid in seen_ids:
                    oid = max(seen_ids, default=0) + 1
                seen_ids.add(oid)
                max_id = max(max_id, oid)
                normalized.append(self._normalize_loaded_object(item, oid))
            except Exception:
                continue
        raw_lights = doc.get("lights")
        norm_lights: list[dict[str, Any]] = []
        max_lid = 0
        if isinstance(raw_lights, list):
            seen_lids: set[int] = set()
            for item in raw_lights[:MAX_LIGHTS]:
                if not isinstance(item, dict):
                    continue
                try:
                    lid = int(item.get("id", 0) or 0)
                    if lid <= 0 or lid in seen_lids:
                        lid = max(seen_lids, default=0) + 1
                    seen_lids.add(lid)
                    max_lid = max(max_lid, lid)
                    norm_lights.append(_normalize_light(item, lid))
                except Exception:
                    continue
        if not norm_lights:
            norm_lights = _default_lights()
            max_lid = len(norm_lights)
        with self._lock:
            self._push_undo_locked()
            self._objects = normalized
            self._lights = norm_lights
            self._next_id = max(int(doc.get("next_id", 1) or 1), max_id + 1)
            self._next_light_id = max(int(doc.get("next_light_id", 1) or 1), max_lid + 1)
            self._selected_id = doc.get("selected_id") if isinstance(doc.get("selected_id"), int) else None
            if self._selected_id is not None and not any(o["id"] == self._selected_id for o in self._objects):
                self._selected_id = None
            if scene_name:
                self._scene_name = scene_name
            elif isinstance(doc.get("scene"), str) and doc["scene"].strip():
                self._scene_name = doc["scene"].strip()
            if doc.get("mode") in MODES:
                self._mode = doc["mode"]
            self._redo.clear()
            self._revision += 1
            self._last_operation = "load_scene"
            self._emit()
            return self.state()

    def _normalize_loaded_object(self, item: dict[str, Any], oid: int) -> dict[str, Any]:
        kind = str(item.get("kind", "box"))
        size = _vec3(item.get("size"), "taille", [1.0, 1.0, 1.0])
        scale = _vec3(item.get("scale"), "echelle", [1.0, 1.0, 1.0])
        if any(v <= 0 for v in scale):
            raise Scene3DError("echelle_positive_requise")
        mat_in = item.get("material") if isinstance(item.get("material"), dict) else {}
        material = {
            "color": _color(mat_in.get("color", item.get("color")), "#c5c24d"),
            "metalness": max(0.0, min(1.0, _finite(mat_in.get("metalness", 0.1), "metalness"))),
            "roughness": max(0.0, min(1.0, _finite(mat_in.get("roughness", 0.55), "roughness"))),
            "opacity": max(0.05, min(1.0, _finite(mat_in.get("opacity", 1.0), "opacity"))),
            "emissive": _color(mat_in.get("emissive"), "#000000"),
            "emissive_intensity": max(0.0, min(5.0, _finite(mat_in.get("emissive_intensity", 0.0), "emissive_intensity"))),
        }
        return {
            "id": oid,
            "name": str(item.get("name") or f"{kind}_{oid}").strip()[:80],
            "kind": kind,
            "parent_id": item.get("parent_id") if isinstance(item.get("parent_id"), int) else None,
            "position": _vec3(item.get("position"), "position", [0.0, 0.0, 0.0]),
            "rotation": _vec3(item.get("rotation"), "rotation", [0.0, 0.0, 0.0]),
            "scale": scale,
            "size": size,
            "material": material,
            "animation": _normalize_animation(item.get("animation")),
            "model_url": item.get("model_url") if isinstance(item.get("model_url"), str) else None,
            "template": item.get("template") if isinstance(item.get("template"), str) else None,
            "note": str(item.get("note", ""))[:240],
            "created_at": str(item.get("created_at") or _now_iso()),
            "updated_at": _now_iso(),
        }

    def reset(self, *, scene_name: str = "scene") -> dict[str, Any]:
        with self._lock:
            self._push_undo_locked()
            self._objects = []
            self._lights = _default_lights()
            self._next_light_id = len(self._lights) + 1
            self._selected_id = None
            self._scene_name = scene_name
            self._redo.clear()
            self._revision += 1
            self._last_operation = "new_scene"
            self._emit()
            return self.state()

    # ------------------------------------------------------------ historique
    def _snapshot_locked(self) -> dict[str, Any]:
        return {
            "objects": copy.deepcopy(self._objects),
            "lights": copy.deepcopy(self._lights),
            "next_light_id": self._next_light_id,
            "selected_id": self._selected_id,
            "next_id": self._next_id,
        }

    def _push_undo_locked(self) -> None:
        self._undo.append(self._snapshot_locked())
        if len(self._undo) > MAX_HISTORY:
            del self._undo[0]
        self._redo.clear()

    def _commit(self, operation: str) -> None:
        with self._lock:
            self._revision += 1
            self._last_operation = operation
        self._emit()

    def undo(self) -> dict[str, Any]:
        with self._lock:
            if not self._undo:
                raise Scene3DError("aucune_action_a_annuler")
            self._redo.append(self._snapshot_locked())
            snap = self._undo.pop()
            self._objects = snap["objects"]
            self._lights = snap.get("lights", _default_lights())
            self._next_light_id = snap.get("next_light_id", len(self._lights) + 1)
            self._selected_id = snap["selected_id"]
            self._next_id = snap["next_id"]
            self._revision += 1
            self._last_operation = "undo"
            # On ne republie pas de snapshot historique : l'état restauré est la référence.
            state = self.state()
        self._emit()
        return state

    def redo(self) -> dict[str, Any]:
        with self._lock:
            if not self._redo:
                raise Scene3DError("aucune_action_a_retablir")
            self._undo.append(self._snapshot_locked())
            snap = self._redo.pop()
            self._objects = snap["objects"]
            self._lights = snap.get("lights", _default_lights())
            self._next_light_id = snap.get("next_light_id", len(self._lights) + 1)
            self._selected_id = snap["selected_id"]
            self._next_id = snap["next_id"]
            self._revision += 1
            self._last_operation = "redo"
            state = self.state()
        self._emit()
        return state

    # ------------------------------------------------------------- recherche
    @staticmethod
    def _ambiguous_error(candidates: list[dict[str, Any]]) -> Scene3DError:
        cands = [{"id": o["id"], "name": o["name"], "kind": o.get("kind")} for o in candidates[:8]]
        return Scene3DError(f"objet_ambigu:{json.dumps(cands, ensure_ascii=False)}")

    @staticmethod
    def _matches_kind(obj: dict[str, Any], token: str) -> bool:
        kind = str(obj.get("kind") or "")
        template = _norm(obj.get("template") or "")
        for canonical, synonyms in KIND_SYNONYMS.items():
            if token in synonyms:
                if kind == canonical:
                    return True
                if canonical == "group" and obj.get("template") == "group":
                    return True
                if canonical == "imported" and obj.get("model_url"):
                    return True
        for canonical, synonyms in TEMPLATE_SYNONYMS.items():
            if token in synonyms and (template == canonical or kind == canonical):
                return True
        return False

    @staticmethod
    def _matches_color(obj: dict[str, Any], token: str) -> bool:
        material = obj.get("material") if isinstance(obj.get("material"), dict) else {}
        color = str(material.get("color") or "").lower()
        wanted = COLOR_NAMES.get(token)
        if wanted is not None:
            return color == wanted.lower()
        if token.startswith("#") and len(token) in (4, 7):
            try:
                return _color(token, color) == color
            except Scene3DError:
                return False
        return False

    def _find_one_locked(self, ref: Any, *, required: bool = True) -> dict[str, Any] | None:
        if ref is None or (isinstance(ref, str) and not ref.strip()):
            if self._selected_id is not None:
                for obj in self._objects:
                    if obj["id"] == self._selected_id:
                        return obj
            if required:
                raise Scene3DError("aucun_objet_selectionne")
            return None
        if isinstance(ref, (int, float)) and not isinstance(ref, bool):
            oid = int(ref)
            for obj in self._objects:
                if obj["id"] == oid:
                    return obj
            if required:
                raise Scene3DError(f"objet_introuvable:{oid}")
            return None
        query = _norm(ref)
        if not query:
            if required:
                raise Scene3DError("reference_objet_vide")
            return None

        # Sélection courante et « le dernier ».
        selection_keys = {"selection", "selectionne", "selectionnee", "objet selectionne", "courant", "current"}
        without_fillers = " ".join(t for t in query.split() if t not in _REF_FILLERS).strip()
        if query in selection_keys or without_fillers in selection_keys:
            if self._selected_id is not None:
                for obj in self._objects:
                    if obj["id"] == self._selected_id:
                        return obj
            if required:
                raise Scene3DError("aucun_objet_selectionne")
            return None
        if query in {"dernier", "le dernier", "derniere", "la derniere", "last", "plus recent"}:
            if self._objects:
                return self._objects[-1]
            if required:
                raise Scene3DError("scene_vide")
            return None

        exact = [o for o in self._objects if _norm(o["name"]) == query]
        if len(exact) == 1:
            return exact[0]
        if len(exact) > 1:
            raise self._ambiguous_error(exact)

        # Pièce nommée d'un modèle : « porte » cible « maison_porte », pas « maison_porte_cadre ».
        suffix_exact = []
        for obj in self._objects:
            raw_name = str(obj.get("name") or "")
            if "_" not in raw_name:
                continue
            parts = raw_name.rsplit("_", 1)
            if _norm(parts[1]) == without_fillers:
                suffix_exact.append(obj)
        if len(suffix_exact) == 1:
            return suffix_exact[0]
        if len(suffix_exact) > 1:
            raise self._ambiguous_error(suffix_exact)

        tokens = [t for t in query.split() if t and t not in _REF_FILLERS]
        want_last = any(t in {"dernier", "derniere", "last", "recent"} for t in tokens)
        semantic_tokens = [t for t in tokens if t not in {"dernier", "derniere", "last", "recent"}]
        if semantic_tokens:
            kind_tokens = [t for t in semantic_tokens if any(t in s for s in KIND_SYNONYMS.values()) or any(t in s for s in TEMPLATE_SYNONYMS.values())]
            color_tokens = [t for t in semantic_tokens if t in COLOR_NAMES]
            name_tokens = [t for t in semantic_tokens if t not in kind_tokens and t not in color_tokens]

            candidates: list[dict[str, Any]] = []
            for obj in self._objects:
                name_norm = _norm(obj.get("name") or "")
                ok = True
                for tok in kind_tokens:
                    if not (self._matches_kind(obj, tok) or tok in name_norm):
                        ok = False
                        break
                if not ok:
                    continue
                for tok in color_tokens:
                    if not (self._matches_color(obj, tok) or tok in name_norm):
                        ok = False
                        break
                if not ok:
                    continue
                for tok in name_tokens:
                    if tok not in name_norm:
                        ok = False
                        break
                if ok:
                    candidates.append(obj)
            if len(candidates) == 1:
                return candidates[0]
            if len(candidates) > 1:
                if want_last or (len(semantic_tokens) == 1 and semantic_tokens[0] in ("dernier", "last")):
                    return candidates[-1]
                raise self._ambiguous_error(candidates)

        partial = [o for o in self._objects if query in _norm(o["name"]) or _norm(o["name"]) in query]
        if len(partial) == 1:
            return partial[0]
        if len(partial) > 1:
            if any(t in {"dernier", "derniere", "last"} for t in query.split()):
                return partial[-1]
            raise self._ambiguous_error(partial)
        if required:
            raise Scene3DError(f"objet_introuvable:{ref}")
        return None

    def _resolve_targets_locked(self, refs: Any, *, require_selected: bool = True) -> list[dict[str, Any]]:
        if refs is None:
            if self._selected_id is None:
                if require_selected:
                    raise Scene3DError("aucun_objet_selectionne")
                return []
            obj = self._find_one_locked(None)
            return [obj] if obj else []
        if isinstance(refs, (int, float)) or isinstance(refs, str):
            refs = [refs]
        if not isinstance(refs, (list, tuple)) or not refs:
            raise Scene3DError("aucune_cible")
        found: list[dict[str, Any]] = []
        seen: set[int] = set()
        for ref in refs:
            obj = self._find_one_locked(ref)
            if obj is not None and obj["id"] not in seen:
                seen.add(obj["id"])
                found.append(obj)
        if not found:
            raise Scene3DError("aucune_cible_trouvee")
        return found

    @staticmethod
    def _target_refs(name: Any, oid: Any, refs: Any) -> Any:
        if refs is not None:
            return refs
        if oid is not None:
            return oid
        return name

    def _new_object_locked(self, spec: dict[str, Any]) -> dict[str, Any]:
        if len(self._objects) >= MAX_OBJECTS:
            raise Scene3DError("limite_objets_atteinte")
        oid = self._next_id
        self._next_id += 1
        obj = {
            "id": oid,
            "name": str(spec.get("name") or f"{spec.get('kind', 'objet')}_{oid}").strip()[:80],
            "kind": spec["kind"],
            "parent_id": spec.get("parent_id"),
            "position": list(spec.get("position", [0.0, 0.0, 0.0])),
            "rotation": list(spec.get("rotation", [0.0, 0.0, 0.0])),
            "scale": list(spec.get("scale", [1.0, 1.0, 1.0])),
            "size": list(spec.get("size", [1.0, 1.0, 1.0])),
            "material": copy.deepcopy(spec.get("material")),
            "animation": _normalize_animation(spec.get("animation")),
            "model_url": spec.get("model_url"),
            "template": spec.get("template"),
            "note": str(spec.get("note", ""))[:240],
            "created_at": _now_iso(),
            "updated_at": _now_iso(),
        }
        self._objects.append(obj)
        return obj

    @staticmethod
    def _default_material(color: Any = None, **overrides: Any) -> dict[str, Any]:
        mat = {
            "color": _color(color, "#c5c24d"),
            "metalness": 0.1,
            "roughness": 0.55,
            "opacity": 1.0,
            "emissive": "#000000",
            "emissive_intensity": 0.0,
        }
        for key in ("metalness", "roughness", "opacity", "emissive", "emissive_intensity"):
            if key in overrides and overrides[key] is not None:
                if key == "emissive":
                    mat[key] = _color(overrides[key], "#000000")
                elif key == "metalness" or key == "roughness":
                    mat[key] = max(0.0, min(1.0, _finite(overrides[key], key)))
                elif key == "opacity":
                    mat[key] = max(0.05, min(1.0, _finite(overrides[key], key)))
                elif key == "emissive_intensity":
                    mat[key] = max(0.0, min(5.0, _finite(overrides[key], key)))
        return mat

    # ---------------------------------------------------------- placement
    @staticmethod
    def _local_bounds_from_parts(parts: list[dict[str, Any]]) -> tuple[float, float, float, float]:
        """Emprise XZ locale (minx, maxx, minz, maxz) d'une liste de pièces."""
        boxes: list[tuple[float, float, float, float]] = []
        for part in parts:
            pos = part.get("position") or [0.0, 0.0, 0.0]
            size = part.get("size") or [1.0, 1.0, 1.0]
            scale = part.get("scale") or [1.0, 1.0, 1.0]
            if not (isinstance(pos, (list, tuple)) and len(pos) >= 3):
                pos = [float(pos.get(k, 0.0)) for k in ("x", "y", "z")] if isinstance(pos, dict) else [0.0, 0.0, 0.0]
            if not (isinstance(size, (list, tuple)) and len(size) >= 3):
                size = [1.0, 1.0, 1.0]
            if not (isinstance(scale, (list, tuple)) and len(scale) >= 3):
                scale = [1.0, 1.0, 1.0]
            hx = abs(float(size[0]) * float(scale[0])) / 2.0
            hz = abs(float(size[2]) * float(scale[2])) / 2.0
            cx, cz = float(pos[0]), float(pos[2])
            boxes.append((cx - hx, cx + hx, cz - hz, cz + hz))
        if not boxes:
            return (-0.5, 0.5, -0.5, 0.5)
        return (
            min(b[0] for b in boxes), max(b[1] for b in boxes),
            min(b[2] for b in boxes), max(b[3] for b in boxes),
        )

    def _object_world_bounds_locked(
        self,
        obj: dict[str, Any],
        by_parent: dict[int, list[dict[str, Any]]],
        origin: tuple[float, float, float],
        parent_scale: tuple[float, float, float],
        stack: set[int],
    ) -> tuple[float, float, float, float] | None:
        oid = int(obj["id"])
        if oid in stack:
            return None
        pos = obj.get("position") or [0.0, 0.0, 0.0]
        scl = obj.get("scale") or [1.0, 1.0, 1.0]
        center = (origin[0] + parent_scale[0] * float(pos[0]),
                  origin[1] + parent_scale[1] * float(pos[1]),
                  origin[2] + parent_scale[2] * float(pos[2]))
        wscale = (parent_scale[0] * float(scl[0]), parent_scale[1] * float(scl[1]), parent_scale[2] * float(scl[2]))
        children = by_parent.get(oid, [])
        if children:
            child_boxes = []
            for child in children:
                box = self._object_world_bounds_locked(child, by_parent, center, wscale, stack | {oid})
                if box is not None:
                    child_boxes.append(box)
            if child_boxes:
                return (
                    min(b[0] for b in child_boxes), max(b[1] for b in child_boxes),
                    min(b[2] for b in child_boxes), max(b[3] for b in child_boxes),
                )
        size = obj.get("size") or [1.0, 1.0, 1.0]
        hx = abs(float(size[0]) * wscale[0]) / 2.0
        hz = abs(float(size[2]) * wscale[2]) / 2.0
        return (center[0] - hx, center[0] + hx, center[2] - hz, center[2] + hz)

    def _existing_footprints_locked(self) -> list[tuple[float, float, float, float]]:
        by_parent: dict[int, list[dict[str, Any]]] = {}
        ids = {int(o["id"]) for o in self._objects}
        for obj in self._objects:
            pid = obj.get("parent_id")
            if pid is not None and int(pid) in ids:
                by_parent.setdefault(int(pid), []).append(obj)
        boxes: list[tuple[float, float, float, float]] = []
        for obj in self._objects:
            pid = obj.get("parent_id")
            if pid is not None and int(pid) in ids:
                continue
            box = self._object_world_bounds_locked(obj, by_parent, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), set())
            if box is not None:
                boxes.append(box)
        return boxes

    @staticmethod
    def _footprint_at(
        local: tuple[float, float, float, float],
        scale: Any,
        x: float,
        z: float,
    ) -> tuple[float, float, float, float]:
        scl = scale if isinstance(scale, (list, tuple)) and len(scale) >= 3 else [1.0, 1.0, 1.0]
        sx, sz = abs(float(scl[0])), abs(float(scl[2]))
        return (x + local[0] * sx, x + local[1] * sx, z + local[2] * sz, z + local[3] * sz)

    @staticmethod
    def _footprints_overlap(
        a: tuple[float, float, float, float],
        b: tuple[float, float, float, float],
        margin: float,
    ) -> bool:
        return (
            a[0] < b[1] + margin and a[1] > b[0] - margin
            and a[2] < b[3] + margin and a[3] > b[2] - margin
        )

    def _resolve_free_base_locked(
        self,
        local_bounds: tuple[float, float, float, float],
        base_scale: Any,
        preferred: list[float] | tuple[float, float, float],
        *,
        margin: float = 0.5,
    ) -> list[float]:
        """Place une emprise au sol sans chevaucher les objets existants (XZ)."""
        existing = self._existing_footprints_locked()
        pref = [float(preferred[0]), float(preferred[1]), float(preferred[2])]
        if not existing:
            return pref
        if not any(self._footprints_overlap(self._footprint_at(local_bounds, base_scale, pref[0], pref[2]), b, margin) for b in existing):
            return pref
        width = (local_bounds[1] - local_bounds[0]) * abs(float(base_scale[0]))
        depth = (local_bounds[3] - local_bounds[2]) * abs(float(base_scale[2]))
        step_x = max(1.5, width + margin + 0.35)
        step_z = max(1.5, depth + margin + 0.35)
        for ring in range(1, 33):
            offsets: list[tuple[int, int]] = []
            for ix in range(-ring, ring + 1):
                offsets.append((ix, -ring))
                offsets.append((ix, ring))
            for iz in range(-ring + 1, ring):
                offsets.append((-ring, iz))
                offsets.append((ring, iz))
            offsets.sort(key=lambda p: (p[0] * p[0] + p[1] * p[1], abs(p[0]), abs(p[1]), p[0], p[1]))
            for ix, iz in offsets:
                x = pref[0] + ix * step_x
                z = pref[2] + iz * step_z
                if not any(
                    self._footprints_overlap(self._footprint_at(local_bounds, base_scale, x, z), b, margin)
                    for b in existing
                ):
                    return [x, pref[1], z]
        return [pref[0] + 33 * step_x, pref[1], pref[2]]

    # ---------------------------------------------------------- création
    def create_primitive(
        self,
        kind: str = "box",
        *,
        name: str | None = None,
        color: str | None = None,
        position: Any = None,
        rotation: Any = None,
        scale: Any = None,
        size: Any = None,
        material: dict[str, Any] | None = None,
        parent: Any = None,
        note: str = "",
    ) -> dict[str, Any]:
        kind_norm = str(kind or "box").strip().lower()
        if kind_norm not in PRIMITIVES:
            raise Scene3DError(f"primitive_inconnue:{kind_norm}")
        pos = _vec3(position, "position", [0.0, 0.0, 0.0])
        rot = _vec3(rotation, "rotation", [0.0, 0.0, 0.0])
        scl = _vec3(scale, "echelle", [1.0, 1.0, 1.0])
        if any(v <= 0 or v > 1000 for v in scl):
            raise Scene3DError("echelle_invalide")
        sz = _vec3(size, "taille", [1.0, 1.0, 1.0])
        if any(v <= 0 or v > 1000 for v in sz):
            raise Scene3DError("taille_invalide")
        mat_in = material if isinstance(material, dict) else {}
        mat = self._default_material(color if color is not None else mat_in.get("color"), **mat_in)
        with self._lock:
            parent_id = None
            if parent is not None:
                parent_obj = self._find_one_locked(parent)
                parent_id = parent_obj["id"] if parent_obj else None
            if parent_id is None and position is None:
                local = self._local_bounds_from_parts([{"position": pos, "size": sz, "scale": scl}])
                pos = self._resolve_free_base_locked(local, scl, pos)
            self._push_undo_locked()
            obj = self._new_object_locked(
                {
                    "kind": kind_norm,
                    "name": name,
                    "position": pos,
                    "rotation": rot,
                    "scale": scl,
                    "size": sz,
                    "material": mat,
                    "parent_id": parent_id,
                    "note": note,
                }
            )
            self._selected_id = obj["id"]
            result = copy.deepcopy(obj)
            state = self.state()
        self._commit("create_primitive")
        return {"ok": True, "object": result, "state": state}

    def create_procedural_model(
        self,
        template: str = "robot",
        *,
        name: str | None = None,
        position: Any = None,
        rotation: Any = None,
        scale: Any = None,
        color: str | None = None,
        scale_factor: float = 1.0,
    ) -> dict[str, Any]:
        """Assemblage procédural de primitives (pas une génération IA 3D)."""
        tpl = _norm(template)
        base_pos = _vec3(position, "position", [0.0, 0.0, 0.0])
        base_rot = _vec3(rotation, "rotation", [0.0, 0.0, 0.0])
        base_scale = _vec3(scale, "echelle", [1.0, 1.0, 1.0])
        sf = _finite(scale_factor, "facteur_echelle")
        if sf <= 0:
            raise Scene3DError("facteur_echelle_invalide")
        base_scale = [v * sf for v in base_scale]
        main_color = _color(color, "#c5c24d")
        if tpl in ("village", "hameau", "bourg", "ville"):
            return self._create_village(
                name=name,
                position=base_pos,
                rotation=base_rot,
                scale=base_scale,
                color=color,
            )
        if tpl in ("foret", "forest", "bosquet", "jungle"):
            return self._create_forest(
                name=name,
                position=base_pos,
                rotation=base_rot,
                scale=base_scale,
                color=color,
            )
        parts: list[dict[str, Any]] = []
        detailed = build_detailed_template(tpl, main_color)
        if detailed is not None:
            report = validate_model_definition({"parts": detailed})
            if not report["valid"]:
                raise Scene3DError("modele_detaille_invalide:" + ";".join(report["errors"][:4]))
            parts = detailed
        elif tpl in ("robot", "automate"):
            parts = [
                {"kind": "box", "suffix": "corps", "position": [0, 1.0, 0], "size": [0.7, 0.9, 0.4], "color": main_color, "material": {"metalness": 0.6, "roughness": 0.3}},
                {"kind": "sphere", "suffix": "tete", "position": [0, 1.75, 0], "size": [0.5, 0.5, 0.5], "color": "#d8e6f0", "material": {"metalness": 0.4, "roughness": 0.3}},
                {"kind": "box", "suffix": "bras_gauche", "position": [-0.55, 1.05, 0], "size": [0.18, 0.75, 0.18], "color": main_color},
                {"kind": "box", "suffix": "bras_droit", "position": [0.55, 1.05, 0], "size": [0.18, 0.75, 0.18], "color": main_color},
                {"kind": "box", "suffix": "jambe_gauche", "position": [-0.2, 0.3, 0], "size": [0.22, 0.6, 0.24], "color": "#46515f"},
                {"kind": "box", "suffix": "jambe_droite", "position": [0.2, 0.3, 0], "size": [0.22, 0.6, 0.24], "color": "#46515f"},
                {"kind": "sphere", "suffix": "oeil_gauche", "position": [-0.12, 1.82, 0.23], "size": [0.1, 0.1, 0.06], "color": "#c5c24d", "material": {"emissive": "#c5c24d", "emissive_intensity": 1.2}},
                {"kind": "sphere", "suffix": "oeil_droit", "position": [0.12, 1.82, 0.23], "size": [0.1, 0.1, 0.06], "color": "#c5c24d", "material": {"emissive": "#c5c24d", "emissive_intensity": 1.2}},
            ]
        elif tpl in ("piscine", "pool"):
            parts = [
                {"kind": "box", "suffix": "bord", "position": [0, 0.06, 0], "size": [3.0, 0.12, 2.0], "color": "#d9dde2"},
                {"kind": "box", "suffix": "eau", "position": [0, 0.08, 0], "size": [2.6, 0.08, 1.6], "color": "#2bb8ff", "material": {"opacity": 0.72, "roughness": 0.12, "metalness": 0.1}},
            ]
        elif tpl in ("chaise", "chair"):
            parts = [
                {"kind": "box", "suffix": "assise", "position": [0, 0.46, 0], "size": [0.55, 0.08, 0.55], "color": main_color},
                {"kind": "box", "suffix": "dossier", "position": [0, 0.82, -0.24], "size": [0.55, 0.7, 0.08], "color": main_color},
                {"kind": "cylinder", "suffix": "pied_1", "position": [-0.22, 0.22, -0.22], "size": [0.06, 0.44, 0.06], "color": "#7f8c9a", "material": {"metalness": 0.7}},
                {"kind": "cylinder", "suffix": "pied_2", "position": [0.22, 0.22, -0.22], "size": [0.06, 0.44, 0.06], "color": "#7f8c9a", "material": {"metalness": 0.7}},
                {"kind": "cylinder", "suffix": "pied_3", "position": [-0.22, 0.22, 0.22], "size": [0.06, 0.44, 0.06], "color": "#7f8c9a", "material": {"metalness": 0.7}},
                {"kind": "cylinder", "suffix": "pied_4", "position": [0.22, 0.22, 0.22], "size": [0.06, 0.44, 0.06], "color": "#7f8c9a", "material": {"metalness": 0.7}},
            ]
        elif tpl in ("table",):
            parts = [
                {"kind": "box", "suffix": "plateau", "position": [0, 0.75, 0], "size": [1.6, 0.08, 0.9], "color": main_color},
                {"kind": "box", "suffix": "pied_gauche", "position": [-0.7, 0.37, 0], "size": [0.08, 0.74, 0.7], "color": "#475569", "material": {"metalness": 0.6}},
                {"kind": "box", "suffix": "pied_droit", "position": [0.7, 0.37, 0], "size": [0.08, 0.74, 0.7], "color": "#475569", "material": {"metalness": 0.6}},
            ]
        elif tpl in ("arbre", "tree"):
            parts = [
                {"kind": "cylinder", "suffix": "tronc", "position": [0, 0.9, 0], "size": [0.28, 1.8, 0.28], "color": "#7a5230"},
                {"kind": "sphere", "suffix": "feuillage", "position": [0, 2.4, 0], "size": [1.6, 1.6, 1.6], "color": "#2f9e44"},
            ]
        else:
            raise Scene3DError(f"modele_procedural_inconnu:{template}")
        group_name = (name or tpl).strip()[:60] or tpl
        mat = self._default_material(main_color)
        with self._lock:
            if len(self._objects) + len(parts) + 1 > MAX_OBJECTS:
                raise Scene3DError("limite_objets_atteinte")
            self._push_undo_locked()
            group = self._new_object_locked(
                {
                    "kind": "box",
                    "name": group_name,
                    "position": base_pos,
                    "rotation": base_rot,
                    "scale": base_scale,
                    "size": [1.0, 1.0, 1.0],
                    "material": mat,
                    "template": tpl,
                    "note": f"assemblage procédural de primitives ({tpl})",
                }
            )
            children: list[dict[str, Any]] = []
            for idx, part in enumerate(parts):
                pmat = self._default_material(part.get("color", main_color), **part.get("material", {}))
                child = self._new_object_locked(
                    {
                        "kind": part["kind"],
                        "name": f"{group_name}_{part.get('suffix', idx)}",
                        "parent_id": group["id"],
                        "position": part.get("position", [0, 0, 0]),
                        "rotation": part.get("rotation", [0, 0, 0]),
                        "scale": part.get("scale", [1, 1, 1]),
                        "size": part.get("size", [1, 1, 1]),
                        "material": pmat,
                        "note": f"partie de {group_name}",
                    }
                )
                children.append(copy.deepcopy(child))
            # Le groupe porte le transform ; ses enfants sont des parties locales.
            # On masque le volume du parent dans le rendu (kind=group côté UI).
            group["kind"] = "group"
            self._selected_id = group["id"]
            result = {"group": copy.deepcopy(group), "children": children}
            state = self.state()
        self._commit("create_procedural_model")
        return {
            "ok": True,
            **result,
            "state": state,
            "note": "Assemblage procédural de primitives, pas une génération 3D par IA.",
        }

    def _create_village(
        self,
        *,
        name: str | None,
        position: list[float],
        rotation: list[float],
        scale: list[float],
        color: str | None,
    ) -> dict[str, Any]:
        """Crée un petit village composé de bâtiments, rues et mobilier."""
        root_name = (name or "village").strip()[:60] or "village"
        house_palette = [
            "#d8c6a5", "#c98e69", "#a9b79e", "#d7d1bb", "#c9a7a0", "#c6b67d",
        ]
        if color:
            house_palette = [_color(color, "#d8c6a5")] * len(house_palette)
        house_specs = [
            ("maison_ouest_1", [-4.45, 0, -5.3], [0, 90, 0], house_palette[0]),
            ("maison_ouest_2", [-4.45, 0, 0], [0, 90, 0], house_palette[1]),
            ("maison_ouest_3", [-4.45, 0, 5.3], [0, 90, 0], house_palette[2]),
            ("maison_est_1", [4.45, 0, -5.3], [0, -90, 0], house_palette[3]),
            ("maison_est_2", [4.45, 0, 0], [0, -90, 0], house_palette[4]),
            ("maison_est_3", [4.45, 0, 5.3], [0, -90, 0], house_palette[5]),
        ]
        house_parts = build_detailed_template("maison", house_palette[0]) or []
        tree_parts = build_detailed_template("arbre", "#347e45") or []
        if not house_parts or not tree_parts:
            raise Scene3DError("templates_village_indisponibles")
        for label, parts in (("maison", house_parts), ("arbre", tree_parts)):
            report = validate_model_definition({"parts": parts})
            if not report["valid"]:
                raise Scene3DError(f"modele_village_{label}_invalide:" + ";".join(report["errors"][:4]))

        tree_specs = [
            ("arbre_entree_ouest", [-5.0, 0, -10.0]),
            ("arbre_entree_est", [5.0, 0, -10.0]),
            ("arbre_place_ouest", [-5.0, 0, 10.0]),
            ("arbre_place_est", [5.0, 0, 10.0]),
        ]
        direct_parts: list[dict[str, Any]] = [
            {"kind": "box", "suffix": "terrain_herbe", "position": [0, -0.07, 0], "size": [14.2, 0.14, 23.2], "color": "#56784b"},
            {"kind": "box", "suffix": "route_pavee", "position": [0, 0.02, 0], "size": [2.8, 0.08, 22.2], "color": "#827d73"},
            {"kind": "box", "suffix": "bordure_ouest", "position": [-1.52, 0.09, 0], "size": [0.18, 0.14, 22.2], "color": "#c4b8a2"},
            {"kind": "box", "suffix": "bordure_est", "position": [1.52, 0.09, 0], "size": [0.18, 0.14, 22.2], "color": "#c4b8a2"},
            {"kind": "box", "suffix": "place_centrale", "position": [0, 0.09, 8.6], "size": [6.8, 0.12, 4.8], "color": "#b4a890"},
            {"kind": "box", "suffix": "puits_socle", "position": [0, 0.23, 8.7], "size": [1.55, 0.24, 1.55], "color": "#776c5d"},
            {"kind": "cylinder", "suffix": "puits_pierre", "position": [0, 0.65, 8.7], "size": [1.2, 0.72, 1.2], "color": "#aaa08e"},
            {"kind": "cylinder", "suffix": "puits_eau", "position": [0, 1.02, 8.7], "size": [0.78, 0.04, 0.78], "color": "#4f9fc0", "material": {"metalness": 0.2, "roughness": 0.2}},
            {"kind": "cylinder", "suffix": "puits_poteau_gauche", "position": [-0.56, 1.3, 8.7], "size": [0.12, 1.05, 0.12], "color": "#65452e"},
            {"kind": "cylinder", "suffix": "puits_poteau_droit", "position": [0.56, 1.3, 8.7], "size": [0.12, 1.05, 0.12], "color": "#65452e"},
            {"kind": "box", "suffix": "puits_traverse", "position": [0, 1.82, 8.7], "size": [1.42, 0.14, 0.16], "color": "#65452e"},
            {"kind": "cone", "suffix": "puits_toit", "position": [0, 2.13, 8.7], "size": [1.75, 0.62, 1.75], "color": "#8a4935"},
            {"kind": "cylinder", "suffix": "puits_manivelle", "position": [0.72, 1.45, 8.7], "size": [0.08, 0.5, 0.08], "color": "#bf9c5e", "rotation": [0, 0, 90]},
            {"kind": "box", "suffix": "puits_seau", "position": [0, 1.24, 8.7], "size": [0.28, 0.28, 0.28], "color": "#8c6745"},
            {"kind": "box", "suffix": "panneau_pied_gauche", "position": [-0.85, 0.72, -10.6], "size": [0.12, 1.35, 0.12], "color": "#67472f"},
            {"kind": "box", "suffix": "panneau_pied_droit", "position": [0.85, 0.72, -10.6], "size": [0.12, 1.35, 0.12], "color": "#67472f"},
            {"kind": "box", "suffix": "panneau_village", "position": [0, 1.35, -10.6], "size": [1.95, 0.48, 0.16], "color": "#947148"},
        ]
        for side in (-1, 1):
            for z in (-4.2, 4.2):
                direct_parts.extend([
                    {"kind": "cylinder", "suffix": f"lampadaire_{side}_{z}_pied", "position": [side * 1.93, 0.94, z], "size": [0.12, 1.88, 0.12], "color": "#35424a"},
                    {"kind": "sphere", "suffix": f"lampadaire_{side}_{z}_lampe", "position": [side * 1.93, 1.98, z], "size": [0.3, 0.3, 0.3], "color": "#ffd889", "material": {"emissive": "#ffc86b", "emissive_intensity": 1.1}},
                ])
        for side in (-1, 1):
            for z in (-5.3, 0, 5.3):
                direct_parts.append({
                    "kind": "box", "suffix": f"allee_maison_{side}_{z}",
                    "position": [side * 2.45, 0.12, z], "size": [1.55, 0.06, 0.86], "color": "#c6baa5",
                })
        for side in (-1, 1):
            direct_parts.extend([
                {"kind": "box", "suffix": f"banc_{side}_assise", "position": [side * 2.3, 0.45, 8.6], "size": [0.46, 0.12, 1.45], "color": "#704d35"},
                {"kind": "box", "suffix": f"banc_{side}_pied_1", "position": [side * 2.3, 0.22, 8.1], "size": [0.42, 0.46, 0.12], "color": "#51463d"},
                {"kind": "box", "suffix": f"banc_{side}_pied_2", "position": [side * 2.3, 0.22, 9.1], "size": [0.42, 0.46, 0.12], "color": "#51463d"},
            ])

        total_objects = 1 + len(direct_parts) + sum(1 + len(house_parts) for _ in house_specs) + sum(1 + len(tree_parts) for _ in tree_specs)
        descendants: list[dict[str, Any]] = []
        with self._lock:
            if len(self._objects) + total_objects > MAX_OBJECTS:
                raise Scene3DError("limite_objets_atteinte")
            self._push_undo_locked()
            village = self._new_object_locked({
                "kind": "group", "name": root_name, "position": position,
                "rotation": rotation, "scale": scale, "size": [1, 1, 1],
                "material": self._default_material(color or "#b9a17c"), "template": "village",
                "note": "village procédural : six maisons, quatre arbres, route pavée, place, puits et lampadaires",
            })

            def add_part(parent_id: int, prefix: str, idx: int, part: dict[str, Any]) -> dict[str, Any]:
                child = self._new_object_locked({
                    "kind": part["kind"], "name": f"{prefix}_{part.get('suffix', idx)}"[:80],
                    "parent_id": parent_id, "position": part.get("position", [0, 0, 0]),
                    "rotation": part.get("rotation", [0, 0, 0]), "scale": part.get("scale", [1, 1, 1]),
                    "size": part.get("size", [1, 1, 1]),
                    "material": self._default_material(part.get("color") or "#c5c24d", **(part.get("material") or {})),
                    "note": f"élément de {prefix}",
                })
                descendants.append(copy.deepcopy(child))
                return child

            def add_subgroup(label: str, template: str, pos: list[float], rot: list[float], factor: float, parts: list[dict[str, Any]], wall_color: str) -> None:
                group_name = f"{root_name}_{label}"[:80]
                subgroup = self._new_object_locked({
                    "kind": "group", "name": group_name, "parent_id": village["id"],
                    "position": pos, "rotation": rot, "scale": [factor, factor, factor],
                    "size": [1, 1, 1], "material": self._default_material(wall_color), "template": template,
                    "note": f"{template} détaillé du village",
                })
                descendants.append(copy.deepcopy(subgroup))
                for idx, part in enumerate(parts):
                    add_part(subgroup["id"], group_name, idx, part)

            for label, pos, rot, wall_color in house_specs:
                add_subgroup(label, "maison", pos, rot, 0.56, build_detailed_template("maison", wall_color) or [], wall_color)
            for label, pos in tree_specs:
                add_subgroup(label, "arbre", pos, [0, 0, 0], 0.53, tree_parts, "#347e45")
            for idx, part in enumerate(direct_parts):
                add_part(village["id"], root_name, idx, part)
            self._selected_id = village["id"]
            state = self.state()
        self._commit("create_village")
        return {
            "ok": True, "group": copy.deepcopy(village), "children": descendants,
            "state": state, "note": "Village assemblé : six maisons détaillées, une rue, une place, quatre arbres et du mobilier.",
            "components": {"maisons": len(house_specs), "arbres": len(tree_specs), "elements_decor": len(direct_parts)},
        }

    def create_model_from_definition(
        self,
        definition: Any,
        *,
        name: str | None = None,
        position: Any = None,
        rotation: Any = None,
        scale: Any = None,
        color: str | None = None,
    ) -> dict[str, Any]:
        """Crée un groupe à partir d'une définition JSON validée (aucun code exécuté)."""
        report = validate_model_definition(definition)
        if not report["valid"]:
            raise Scene3DError("definition_invalide:" + ";".join(report["errors"][:5]))
        base_pos = _vec3(position, "position", [0.0, 0.0, 0.0])
        base_rot = _vec3(rotation, "rotation", [0.0, 0.0, 0.0])
        base_scale = _vec3(scale, "echelle", [1.0, 1.0, 1.0])
        group_name = (name or str((definition or {}).get("name") if isinstance(definition, dict) else "") or "modele").strip()[:60]
        main_color = _color(color, "#c5c24d")
        parts = report["parts"]
        with self._lock:
            if len(self._objects) + len(parts) + 1 > MAX_OBJECTS:
                raise Scene3DError("limite_objets_atteinte")
            self._push_undo_locked()
            group = self._new_object_locked(
                {
                    "kind": "group",
                    "name": group_name,
                    "position": base_pos,
                    "rotation": base_rot,
                    "scale": base_scale,
                    "size": [1.0, 1.0, 1.0],
                    "material": self._default_material(main_color),
                    "template": "definition",
                    "note": "modèle JSON validé (pièces nommées, sans code)",
                }
            )
            children = []
            for part in parts:
                pmat = self._default_material(part.get("color") or main_color, **(part.get("material") or {}))
                child = self._new_object_locked(
                    {
                        "kind": part["kind"],
                        "name": f"{group_name}_{part['suffix']}"[:80],
                        "parent_id": group["id"],
                        "position": part.get("position", [0, 0, 0]),
                        "rotation": part.get("rotation", [0, 0, 0]),
                        "scale": part.get("scale", [1, 1, 1]),
                        "size": part.get("size", [1, 1, 1]),
                        "material": pmat,
                        "note": f"partie de {group_name}",
                    }
                )
                children.append(child)
            self._selected_id = group["id"]
            result = {"group": copy.deepcopy(group), "children": [copy.deepcopy(c) for c in children]}
            state = self.state()
        self._commit("create_model_from_definition")
        return {
            "ok": True,
            **result,
            "state": state,
            "validation": {
                "part_count": report["part_count"],
                "warnings": report["warnings"],
                "intersections": report["intersections"],
            },
            "note": "Modèle construit depuis une définition JSON validée, sans code exécuté.",
        }

    def add_model_details(
        self,
        *,
        template: str | None = None,
        name: Any = None,
        id: Any = None,
    ) -> dict[str, Any]:
        """Ajoute des détails à un groupe existant sans recréer le modèle."""
        with self._lock:
            ref = name if (name is not None and str(name).strip()) else id
            group = self._find_one_locked(ref, required=True)
            if group.get("kind") != "group":
                raise Scene3DError("groupe_requis")
            tpl = (template or group.get("template") or "").strip().lower()
            prefix = f"{group['name']}_"
            existing = set()
            for obj in self._objects:
                if obj.get("parent_id") == group["id"] and obj["name"].startswith(prefix):
                    existing.add(obj["name"][len(prefix):])
            extras = build_extra_details(tpl, existing)
            extras = [p for p in extras if p["suffix"] not in existing]
            if not extras:
                return {
                    "ok": True,
                    "group": copy.deepcopy(group),
                    "children": [],
                    "added": 0,
                    "state": self.state(),
                    "note": "Aucun détail supplémentaire disponible pour ce modèle.",
                }
            if len(self._objects) + len(extras) > MAX_OBJECTS:
                raise Scene3DError("limite_objets_atteinte")
            self._push_undo_locked()
            children = []
            for part in extras:
                pmat = self._default_material(part.get("color") or "#c5c24d", **(part.get("material") or {}))
                child = self._new_object_locked(
                    {
                        "kind": part["kind"],
                        "name": f"{group['name']}_{part['suffix']}"[:80],
                        "parent_id": group["id"],
                        "position": part.get("position", [0, 0, 0]),
                        "rotation": part.get("rotation", [0, 0, 0]),
                        "scale": part.get("scale", [1, 1, 1]),
                        "size": part.get("size", [1, 1, 1]),
                        "material": pmat,
                        "note": f"détail ajouté de {group['name']}",
                    }
                )
                children.append(child)
            self._selected_id = group["id"]
            new_group = copy.deepcopy(group)
            state = self.state()
            result_children = [copy.deepcopy(c) for c in children]
        self._commit("add_model_details")
        return {
            "ok": True,
            "group": new_group,
            "children": result_children,
            "added": len(result_children),
            "state": state,
            "note": f"{len(result_children)} détail(s) ajouté(s) sans recréer le modèle.",
        }

    def add_imported_model(
        self,
        name: str,
        model_url: str,
        *,
        position: Any = None,
        rotation: Any = None,
        scale: Any = None,
        color: str | None = None,
    ) -> dict[str, Any]:
        if not isinstance(model_url, str) or not model_url.strip():
            raise Scene3DError("url_modele_manquante")
        pos = _vec3(position, "position", [0.0, 0.0, 0.0])
        rot = _vec3(rotation, "rotation", [0.0, 0.0, 0.0])
        scl = _vec3(scale, "echelle", [1.0, 1.0, 1.0])
        if any(v <= 0 for v in scl):
            raise Scene3DError("echelle_invalide")
        with self._lock:
            self._push_undo_locked()
            obj = self._new_object_locked(
                {
                    "kind": "imported",
                    "name": name or "modele_importe",
                    "position": pos,
                    "rotation": rot,
                    "scale": scl,
                    "size": [1.0, 1.0, 1.0],
                    "material": self._default_material(color or "#cccccc"),
                    "model_url": model_url.strip(),
                    "note": "modèle GLB/GLTF importé",
                }
            )
            self._selected_id = obj["id"]
            result = copy.deepcopy(obj)
            state = self.state()
        self._commit("import_3d_model")
        return {"ok": True, "object": result, "state": state}

    # --------------------------------------------------------- transformations
    def move_object(
        self,
        *,
        name: Any = None,
        id: Any = None,
        objects: Any = None,
        dx: float | None = None,
        dy: float | None = None,
        dz: float | None = None,
        position: Any = None,
        direction: str | None = None,
        distance: float | None = None,
        relative_to: Any = None,
        relation: str | None = None,
        axis: str | None = None,
    ) -> dict[str, Any]:
        refs = self._target_refs(name, id, objects)
        with self._lock:
            targets = self._resolve_targets_locked(refs)
            delta = [0.0, 0.0, 0.0]
            absolute = _vec3(position, "position") if position is not None else None
            if direction is not None:
                dist = _finite(distance if distance is not None else 1.0, "distance")
                mapping = {
                    "gauche": (-dist, 0, 0), "left": (-dist, 0, 0),
                    "droite": (dist, 0, 0), "right": (dist, 0, 0),
                    "haut": (0, dist, 0), "up": (0, dist, 0),
                    "bas": (0, -dist, 0), "down": (0, -dist, 0),
                    "avant": (0, 0, dist), "forward": (0, 0, dist), "front": (0, 0, dist),
                    "arriere": (0, 0, -dist), "back": (0, 0, -dist), "backward": (0, 0, -dist),
                }
                key = _norm(direction)
                if key not in mapping:
                    raise Scene3DError(f"direction_inconnue:{direction}")
                delta = list(mapping[key])
            elif axis is not None and distance is not None:
                ax = _axis_index(axis)
                delta[ax] = _finite(distance, "distance")
            elif dx is not None or dy is not None or dz is not None:
                delta = [_finite(dx or 0.0, "dx"), _finite(dy or 0.0, "dy"), _finite(dz or 0.0, "dz")]

            if relative_to is not None or relation is not None:
                anchor = self._find_one_locked(relative_to if relative_to is not None else targets[0])
                rel = _norm(relation or "a_cote")
                if anchor is None:
                    raise Scene3DError("objet_reference_introuvable")
                if relation is None and relative_to is not None:
                    rel = "a_cote"
                # Place le premier objet ciblé par rapport à l'ancre.
                target = targets[0]
                spacing = 0.25
                ax_t, ax_a = self._half_extents(target), self._half_extents(anchor)
                base = list(anchor["position"])
                offsets = {
                    "a_cote": [ax_a[0] + ax_t[0] + spacing, 0, 0],
                    "next_to": [ax_a[0] + ax_t[0] + spacing, 0, 0],
                    "gauche": [-ax_a[0] - ax_t[0] - spacing, 0, 0],
                    "left": [-ax_a[0] - ax_t[0] - spacing, 0, 0],
                    "droite": [ax_a[0] + ax_t[0] + spacing, 0, 0],
                    "right": [ax_a[0] + ax_t[0] + spacing, 0, 0],
                    "au_dessus": [0, ax_a[1] + ax_t[1] + spacing, 0],
                    "above": [0, ax_a[1] + ax_t[1] + spacing, 0],
                    "dessous": [0, -ax_a[1] - ax_t[1] - spacing, 0],
                    "below": [0, -ax_a[1] - ax_t[1] - spacing, 0],
                    "devant": [0, 0, ax_a[2] + ax_t[2] + spacing],
                    "front": [0, 0, ax_a[2] + ax_t[2] + spacing],
                    "derriere": [0, 0, -ax_a[2] - ax_t[2] - spacing],
                    "behind": [0, 0, -ax_a[2] - ax_t[2] - spacing],
                }
                if rel not in offsets:
                    raise Scene3DError(f"relation_inconnue:{relation}")
                absolute = [base[i] + offsets[rel][i] for i in range(3)]
                targets = [target]

            self._push_undo_locked()
            changed = []
            for obj in targets:
                if absolute is not None:
                    new_pos = list(absolute)
                else:
                    new_pos = [obj["position"][i] + delta[i] for i in range(3)]
                _validate_position(new_pos)
                obj["position"] = new_pos
                obj["updated_at"] = _now_iso()
                changed.append(copy.deepcopy(obj))
            state = self.state()
        self._commit("move_object")
        return {"ok": True, "objects": changed, "state": state}

    def set_object_position(self, *, name: Any = None, id: Any = None, objects: Any = None, position: Any = None) -> dict[str, Any]:
        if position is None:
            raise Scene3DError("position_manquante")
        return self.move_object(name=name, id=id, objects=objects, position=position)

    def rotate_object(
        self,
        *,
        name: Any = None,
        id: Any = None,
        objects: Any = None,
        axis: str = "y",
        degrees: float | None = None,
        rotation: Any = None,
        mode: str = "relative",
    ) -> dict[str, Any]:
        refs = self._target_refs(name, id, objects)
        with self._lock:
            targets = self._resolve_targets_locked(refs)
            self._push_undo_locked()
            changed = []
            if rotation is not None:
                rot_abs = _vec3(rotation, "rotation")
                for obj in targets:
                    obj["rotation"] = [round(float(v), 6) for v in rot_abs]
                    obj["updated_at"] = _now_iso()
                    changed.append(copy.deepcopy(obj))
            else:
                if degrees is None:
                    raise Scene3DError("angle_manquant")
                deg = _finite(degrees, "angle")
                ax_idx = _axis_index(axis)
                if _norm(mode) in ("absolute", "absolu", "set", "definir"):
                    for obj in targets:
                        rot = list(obj["rotation"])
                        rot[ax_idx] = round(deg, 6)
                        obj["rotation"] = rot
                        obj["updated_at"] = _now_iso()
                        changed.append(copy.deepcopy(obj))
                else:
                    for obj in targets:
                        rot = list(obj["rotation"])
                        # Conserve l'angle exact demandé (90, 180, 360, -270...).
                        rot[ax_idx] = round(float(rot[ax_idx]) + deg, 6)
                        obj["rotation"] = rot
                        obj["updated_at"] = _now_iso()
                        changed.append(copy.deepcopy(obj))
            state = self.state()
        self._commit("rotate_object")
        return {"ok": True, "objects": changed, "state": state}

    def set_object_rotation(self, *, name: Any = None, id: Any = None, objects: Any = None, rotation: Any = None) -> dict[str, Any]:
        if rotation is None:
            raise Scene3DError("rotation_manquante")
        return self.rotate_object(name=name, id=id, objects=objects, rotation=rotation)

    def scale_object(
        self,
        *,
        name: Any = None,
        id: Any = None,
        objects: Any = None,
        factor: float | None = None,
        axis: str | None = None,
        scale: Any = None,
        mode: str = "relative",
    ) -> dict[str, Any]:
        refs = self._target_refs(name, id, objects)
        with self._lock:
            targets = self._resolve_targets_locked(refs)
            self._push_undo_locked()
            changed = []
            for obj in targets:
                current = list(obj["scale"])
                if scale is not None:
                    new_scale = _vec3(scale, "echelle")
                else:
                    fac = _finite(factor if factor is not None else 1.0, "facteur")
                    if fac <= 0:
                        raise Scene3DError("facteur_positif_requis")
                    if _norm(mode) in ("absolute", "absolu", "set", "definir"):
                        new_scale = [fac, fac, fac]
                    elif axis is not None:
                        idx = _axis_index(axis)
                        new_scale = list(current)
                        new_scale[idx] = current[idx] * fac
                    else:
                        new_scale = [v * fac for v in current]
                if any(v <= 0 or v > 1000 for v in new_scale):
                    raise Scene3DError("echelle_invalide")
                obj["scale"] = new_scale
                obj["updated_at"] = _now_iso()
                changed.append(copy.deepcopy(obj))
            state = self.state()
        self._commit("scale_object")
        return {"ok": True, "objects": changed, "state": state}

    def set_object_scale(self, *, name: Any = None, id: Any = None, objects: Any = None, scale: Any = None) -> dict[str, Any]:
        if scale is None:
            raise Scene3DError("echelle_manquante")
        return self.scale_object(name=name, id=id, objects=objects, scale=scale)

    def set_material(
        self,
        *,
        name: Any = None,
        id: Any = None,
        objects: Any = None,
        color: str | None = None,
        material: Any = None,
        metalness: float | None = None,
        roughness: float | None = None,
        opacity: float | None = None,
        emissive: str | None = None,
        emissive_intensity: float | None = None,
    ) -> dict[str, Any]:
        refs = self._target_refs(name, id, objects)
        overrides: dict[str, Any] = {}
        if isinstance(material, dict):
            overrides.update(material)
        if color is not None:
            overrides["color"] = color
        if metalness is not None:
            overrides["metalness"] = metalness
        if roughness is not None:
            overrides["roughness"] = roughness
        if opacity is not None:
            overrides["opacity"] = opacity
        if emissive is not None:
            overrides["emissive"] = emissive
        if emissive_intensity is not None:
            overrides["emissive_intensity"] = emissive_intensity
        if not overrides:
            raise Scene3DError("aucune_propriete_materiau")
        allowed = {"color", "metalness", "roughness", "opacity", "emissive", "emissive_intensity"}
        unknown = set(overrides) - allowed
        if unknown:
            raise Scene3DError(f"propriete_materiau_inconnue:{','.join(sorted(unknown))}")
        with self._lock:
            targets = self._resolve_targets_locked(refs)
            self._push_undo_locked()
            changed = []
            expanded: list[dict[str, Any]] = []
            seen_ids: set[int] = set()
            for obj in targets:
                if obj["id"] not in seen_ids:
                    seen_ids.add(obj["id"])
                    expanded.append(obj)
                if obj.get("kind") == "group":
                    # Peindre un groupe propage la matière à tous les descendants (récursif).
                    stack = [o for o in self._objects if o.get("parent_id") == obj["id"]]
                    while stack:
                        child = stack.pop()
                        if child["id"] in seen_ids:
                            continue
                        seen_ids.add(child["id"])
                        expanded.append(child)
                        if child.get("kind") == "group":
                            stack.extend([o for o in self._objects if o.get("parent_id") == child["id"]])
            for obj in expanded:
                mat = copy.deepcopy(obj["material"])
                if "color" in overrides:
                    mat["color"] = _color(overrides["color"], mat.get("color", "#c5c24d"))
                if "metalness" in overrides:
                    mat["metalness"] = max(0.0, min(1.0, _finite(overrides["metalness"], "metalness")))
                if "roughness" in overrides:
                    mat["roughness"] = max(0.0, min(1.0, _finite(overrides["roughness"], "roughness")))
                if "opacity" in overrides:
                    mat["opacity"] = max(0.05, min(1.0, _finite(overrides["opacity"], "opacity")))
                if "emissive" in overrides:
                    mat["emissive"] = _color(overrides["emissive"], "#000000")
                if "emissive_intensity" in overrides:
                    mat["emissive_intensity"] = max(0.0, min(5.0, _finite(overrides["emissive_intensity"], "emissive_intensity")))
                obj["material"] = mat
                obj["updated_at"] = _now_iso()
                changed.append(copy.deepcopy(obj))
            state = self.state()
        self._commit("set_material")
        return {"ok": True, "objects": changed, "state": state}

    def change_color(self, *, name: Any = None, id: Any = None, objects: Any = None, color: str) -> dict[str, Any]:
        return self.set_material(name=name, id=id, objects=objects, color=color)

    def change_material(self, *, name: Any = None, id: Any = None, objects: Any = None, material: Any = None) -> dict[str, Any]:
        if not isinstance(material, dict):
            raise Scene3DError("materiau_invalide")
        return self.set_material(name=name, id=id, objects=objects, material=material)

    def duplicate_object(self, *, name: Any = None, id: Any = None, offset: Any = None) -> dict[str, Any]:
        ref = name if name is not None else id
        with self._lock:
            source = self._find_one_locked(ref)
            if source is None:
                raise Scene3DError("objet_introuvable")
            # Duplique l'objet et, si c'est un groupe, ses enfants.
            group_members = [o for o in self._objects if o.get("parent_id") == source["id"]]
            if len(self._objects) + 1 + len(group_members) > MAX_OBJECTS:
                raise Scene3DError("limite_objets_atteinte")
            off = _vec3(offset, "decalage", [0.35, 0.0, 0.0])
            self._push_undo_locked()
            clone = copy.deepcopy(source)
            clone["id"] = self._next_id
            self._next_id += 1
            clone["name"] = f"{source['name']}_copie"[:80]
            clone["position"] = [source["position"][i] + off[i] for i in range(3)]
            clone["parent_id"] = source.get("parent_id")
            clone["created_at"] = clone["updated_at"] = _now_iso()
            self._objects.append(clone)
            children = []
            for member in group_members:
                child = copy.deepcopy(member)
                child["id"] = self._next_id
                self._next_id += 1
                child["name"] = f"{clone['name']}_{member['name']}"[:80]
                child["parent_id"] = clone["id"]
                child["created_at"] = child["updated_at"] = _now_iso()
                self._objects.append(child)
                children.append(copy.deepcopy(child))
            result = copy.deepcopy(clone)
            state = self.state()
        self._commit("duplicate_object")
        return {"ok": True, "object": result, "children": children, "state": state}

    def delete_object(self, *, name: Any = None, id: Any = None, objects: Any = None) -> dict[str, Any]:
        refs = self._target_refs(name, id, objects)
        with self._lock:
            targets = self._resolve_targets_locked(refs)
            ids = {o["id"] for o in targets}
            # Suppression en cascade des enfants de groupes.
            changed = True
            while changed:
                changed = False
                for o in self._objects:
                    if o.get("parent_id") in ids and o["id"] not in ids:
                        ids.add(o["id"])
                        changed = True
            self._push_undo_locked()
            self._objects = [o for o in self._objects if o["id"] not in ids]
            if self._selected_id in ids:
                self._selected_id = None
            state = self.state()
        self._commit("delete_object")
        return {"ok": True, "deleted": sorted(ids), "state": state}

    def group_objects(self, *, objects: Any, name: str | None = None) -> dict[str, Any]:
        if not isinstance(objects, (list, tuple)) or len(objects) < 2:
            raise Scene3DError("au_moins_deux_objets_requis")
        with self._lock:
            targets = [o for o in self._resolve_targets_locked(objects) if o["kind"] != "group"]
            if len(targets) < 2:
                raise Scene3DError("au_moins_deux_objets_requis")
            self._push_undo_locked()
            # Groupe positionné au barycentre, enfants placés en coordonnées locales.
            center = [sum(o["position"][i] for o in targets) / len(targets) for i in range(3)]
            group = self._new_object_locked(
                {
                    "kind": "group",
                    "name": name or "groupe",
                    "position": center,
                    "rotation": [0, 0, 0],
                    "scale": [1, 1, 1],
                    "size": [1, 1, 1],
                    "material": self._default_material("#ffffff"),
                    "note": "groupe",
                }
            )
            for obj in targets:
                obj["parent_id"] = group["id"]
                obj["position"] = [obj["position"][i] - center[i] for i in range(3)]
                obj["updated_at"] = _now_iso()
            self._selected_id = group["id"]
            state = self.state()
        self._commit("group_objects")
        return {"ok": True, "group": copy.deepcopy(group), "state": state}

    def ungroup_objects(self, *, name: Any = None, id: Any = None) -> dict[str, Any]:
        ref = name if name is not None else id
        with self._lock:
            group = self._find_one_locked(ref)
            if group is None:
                raise Scene3DError("objet_introuvable")
            children = [o for o in self._objects if o.get("parent_id") == group["id"]]
            if not children:
                raise Scene3DError("objet_n_est_pas_un_groupe")
            self._push_undo_locked()
            gpos = group["position"]
            for child in children:
                child["parent_id"] = None
                child["position"] = [child["position"][i] + gpos[i] for i in range(3)]
                child["updated_at"] = _now_iso()
            self._objects = [o for o in self._objects if o["id"] != group["id"]]
            self._selected_id = children[0]["id"] if children else None
            state = self.state()
        self._commit("ungroup_objects")
        return {"ok": True, "children": [copy.deepcopy(c) for c in children], "state": state}

    def align_objects(self, *, objects: Any, axis: str = "x", spacing: float | None = None) -> dict[str, Any]:
        """Aligne plusieurs objets sur un axe (et les espace régulièrement si demandé)."""
        if not isinstance(objects, (list, tuple)) or len(objects) < 2:
            raise Scene3DError("au_moins_deux_objets_requis")
        idx = _axis_index(axis)
        with self._lock:
            targets = self._resolve_targets_locked(objects)
            if len(targets) < 2:
                raise Scene3DError("au_moins_deux_objets_requis")
            self._push_undo_locked()
            ref_value = targets[0]["position"][idx]
            if spacing is None:
                new_values = [ref_value] * len(targets)
            else:
                gap = _finite(spacing, "espacement")
                step = abs(gap)
                order = sorted(targets, key=lambda o: o["position"][idx])
                total = step * (len(order) - 1)
                start = ref_value - total / 2.0
                new_values = []
                pos_map = {}
                for i, obj in enumerate(order):
                    pos_map[obj["id"]] = start + i * step
                new_values = [pos_map[o["id"]] for o in targets]
            for obj, val in zip(targets, new_values, strict=True):
                obj["position"][idx] = val
                obj["updated_at"] = _now_iso()
            state = self.state()
            changed = [copy.deepcopy(o) for o in targets]
        self._commit("align_objects")
        return {"ok": True, "objects": changed, "axis": "xyz"[idx], "state": state}

    def select_object(self, *, name: Any = None, id: Any = None, clear: bool = False) -> dict[str, Any]:
        with self._lock:
            if clear or (name is None and id is None):
                self._selected_id = None
                obj = None
            else:
                obj = self._find_one_locked(name if name is not None else id)
                self._selected_id = obj["id"] if obj else None
            state = self.state()
        self._emit()
        return {"ok": True, "selected": copy.deepcopy(obj), "selected_id": self._selected_id, "state": state}

    def get_object_properties(self, *, name: Any = None, id: Any = None) -> dict[str, Any]:
        with self._lock:
            obj = self._find_one_locked(name if name is not None else id)
            if obj is None:
                raise Scene3DError("objet_introuvable")
            children = [
                copy.deepcopy(o) for o in self._objects if o.get("parent_id") == obj["id"]
            ]
            return {"ok": True, "object": copy.deepcopy(obj), "children": children, "state": self.state()}

    def get_scene_objects(self, *, name_contains: str | None = None) -> dict[str, Any]:
        with self._lock:
            objs = copy.deepcopy(self._objects)
            if name_contains:
                q = _norm(name_contains)
                objs = [o for o in objs if q in _norm(o["name"])]
            return {
                "ok": True,
                "objects": objs,
                "selected_id": self._selected_id,
                "mode": self._mode,
                "scene": self._scene_name,
                "count": len(objs),
            }

    # ------------------------------------------------------------- mise à jour UI
    def update_object(
        self,
        obj_id: Any,
        *,
        name: str | None = None,
        position: Any = None,
        rotation: Any = None,
        scale: Any = None,
        size: Any = None,
        material: Any = None,
        color: str | None = None,
        animation: Any = None,
        note: str | None = None,
        parent_id: Any = None,
        update_parent: bool = False,
    ) -> dict[str, Any]:
        """Mise à jour atomique (une seule entrée d'historique) depuis l'éditeur."""
        with self._lock:
            obj = self._find_one_locked(obj_id)
            if obj is None:
                raise Scene3DError("objet_introuvable")
            self._push_undo_locked()
            if name is not None:
                clean = str(name).strip()[:80]
                if clean:
                    obj["name"] = clean
            if position is not None:
                pos = _vec3(position, "position")
                _validate_position(pos)
                obj["position"] = pos
            if rotation is not None:
                obj["rotation"] = [round(v, 6) for v in _vec3(rotation, "rotation")]
            if scale is not None:
                scl = _vec3(scale, "echelle")
                if any(v <= 0 or v > 1000 for v in scl):
                    raise Scene3DError("echelle_invalide")
                obj["scale"] = scl
            if size is not None:
                sz = _vec3(size, "taille")
                if any(v <= 0 or v > 1000 for v in sz):
                    raise Scene3DError("taille_invalide")
                obj["size"] = sz
            if note is not None:
                obj["note"] = str(note)[:240]
            if update_parent:
                obj["parent_id"] = int(parent_id) if parent_id is not None else None
            if animation is not None:
                obj["animation"] = _normalize_animation(animation, obj.get("animation"))
            mat = copy.deepcopy(obj["material"])
            if isinstance(material, dict):
                for key, value in material.items():
                    if value is None:
                        continue
                    if key == "color":
                        mat["color"] = _color(value, mat.get("color", "#c5c24d"))
                    elif key in ("metalness", "roughness"):
                        mat[key] = max(0.0, min(1.0, _finite(value, key)))
                    elif key == "opacity":
                        mat["opacity"] = max(0.05, min(1.0, _finite(value, "opacity")))
                    elif key == "emissive":
                        mat["emissive"] = _color(value, "#000000")
                    elif key == "emissive_intensity":
                        mat["emissive_intensity"] = max(0.0, min(5.0, _finite(value, "emissive_intensity")))
            if color is not None:
                mat["color"] = _color(color, mat.get("color", "#c5c24d"))
            obj["material"] = mat
            obj["updated_at"] = _now_iso()
            changed = copy.deepcopy(obj)
            state = self.state()
        self._commit("update_object")
        return {"ok": True, "object": changed, "state": state}

    # ------------------------------------------------------------- animations
    def set_animation(
        self,
        *,
        name: Any = None,
        id: Any = None,
        objects: Any = None,
        kind: str = "none",
        speed: float | None = None,
        amplitude: float | None = None,
        axis: str | None = None,
    ) -> dict[str, Any]:
        refs = self._target_refs(name, id, objects)
        patch: dict[str, Any] = {"kind": kind}
        if speed is not None:
            patch["speed"] = speed
        if amplitude is not None:
            patch["amplitude"] = amplitude
        if axis is not None:
            patch["axis"] = axis
        with self._lock:
            targets = self._resolve_targets_locked(refs)
            self._push_undo_locked()
            updated = []
            for obj in targets:
                obj["animation"] = _normalize_animation(patch, obj.get("animation"))
                obj["updated_at"] = _now_iso()
                updated.append(copy.deepcopy(obj))
            state = self.state()
        self._commit("set_animation")
        return {"ok": True, "objects": updated, "state": state}

    # ------------------------------------------------------------- lumières
    def list_lights(self) -> dict[str, Any]:
        with self._lock:
            return {"ok": True, "lights": copy.deepcopy(self._lights)}

    def add_light(
        self,
        kind: str = "point",
        *,
        name: str | None = None,
        color: str = "#ffffff",
        intensity: float = 1.0,
        position: Any = None,
        cast_shadow: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            if len(self._lights) >= MAX_LIGHTS:
                raise Scene3DError("limite_lumieres_atteinte")
            lid = self._next_light_id
            light = _normalize_light(
                {
                    "name": name,
                    "kind": kind,
                    "color": color,
                    "intensity": intensity,
                    "position": position,
                    "cast_shadow": cast_shadow,
                },
                lid,
            )
            self._push_undo_locked()
            self._next_light_id = lid + 1
            self._lights.append(light)
            saved = copy.deepcopy(light)
            state = self.state()
        self._commit("add_light")
        return {"ok": True, "light": saved, "state": state}

    def update_light(
        self,
        light_id: Any,
        *,
        name: str | None = None,
        color: str | None = None,
        intensity: float | None = None,
        position: Any = None,
        cast_shadow: bool | None = None,
    ) -> dict[str, Any]:
        try:
            lid = int(light_id)
        except (TypeError, ValueError) as exc:
            raise Scene3DError("id_lumiere_invalide") from exc
        with self._lock:
            target = next((l for l in self._lights if l["id"] == lid), None)
            if target is None:
                raise Scene3DError("lumiere_introuvable")
            self._push_undo_locked()
            merged = dict(target)
            if name is not None:
                clean = str(name).strip()[:80]
                if clean:
                    merged["name"] = clean
            if color is not None:
                merged["color"] = color
            if intensity is not None:
                merged["intensity"] = intensity
            if position is not None:
                merged["position"] = position
            if cast_shadow is not None:
                merged["cast_shadow"] = cast_shadow
            normalized = _normalize_light(merged, lid)
            target.clear()
            target.update(normalized)
            saved = copy.deepcopy(target)
            state = self.state()
        self._commit("update_light")
        return {"ok": True, "light": saved, "state": state}

    def delete_light(self, light_id: Any) -> dict[str, Any]:
        try:
            lid = int(light_id)
        except (TypeError, ValueError) as exc:
            raise Scene3DError("id_lumiere_invalide") from exc
        with self._lock:
            idx = next((i for i, l in enumerate(self._lights) if l["id"] == lid), None)
            if idx is None:
                raise Scene3DError("lumiere_introuvable")
            self._push_undo_locked()
            removed = self._lights.pop(idx)
            state = self.state()
        self._commit("delete_light")
        return {"ok": True, "deleted": removed, "state": state}

    # ------------------------------------------------------------- modes
    def set_mode(self, mode: str) -> dict[str, Any]:
        mode_norm = str(mode or "").strip().lower()
        if mode_norm not in MODES:
            raise Scene3DError(f"mode_3d_invalide:{mode}")
        with self._lock:
            self._mode = mode_norm
            state = self.state()
        self._emit()
        return {"ok": True, "state": state}

    def _half_extents(self, obj: dict[str, Any]) -> list[float]:
        size = obj.get("size") or [1.0, 1.0, 1.0]
        scale = obj.get("scale") or [1.0, 1.0, 1.0]
        return [abs(size[i] * scale[i]) / 2.0 for i in range(3)]


# ------------------------------------------------------------------ utilitaires
def _validate_position(pos: list[float]) -> None:
    for value in pos:
        if not math.isfinite(value) or abs(value) > 10000:
            raise Scene3DError("position_hors_limites")


def _axis_index(axis: str) -> int:
    key = _norm(axis)
    mapping = {"x": 0, "y": 1, "z": 2, "horizontal": 0, "vertical": 1, "profondeur": 2}
    if key not in mapping:
        raise Scene3DError(f"axe_inconnu:{axis}")
    return mapping[key]


def _wrap_angle(deg: float) -> float:
    out = math.fmod(float(deg), 360.0)
    if out > 180.0:
        out -= 360.0
    if out <= -180.0:
        out += 360.0
    return round(out, 6)


class SceneLibrary:
    """Sauvegarde / chargement des scènes nommées dans ``data/scenes``."""

    def __init__(self, store: SceneStore, directory: str | Path) -> None:
        self.store = store
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    @staticmethod
    def _slug(name: str) -> str:
        raw = _norm(name).replace(" ", "_")
        raw = re.sub(r"[^a-z0-9_\-]", "", raw)
        return raw[:60] or "scene"

    def save_scene(self, name: str | None = None) -> dict[str, Any]:
        doc = self.store.export_document()
        scene_name = (name or doc.get("scene") or "scene").strip()[:60] or "scene"
        doc["scene"] = scene_name
        slug = self._slug(scene_name)
        target = self.directory / f"{slug}.json"
        with self._lock:
            target.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.store._lock:  # noqa: SLF001
            self.store._scene_name = scene_name
        self.store._emit()
        return {"ok": True, "scene": scene_name, "slug": slug, "file": str(target.name), "objects": len(doc["objects"])}

    def load_scene(self, name: str) -> dict[str, Any]:
        slug = self._slug(name)
        target = self.directory / f"{slug}.json"
        if not target.exists():
            # Permet de retrouver une scène par son nom enregistré sans slug exact.
            matches = list(self.directory.glob("*.json"))
            found = None
            for path in matches:
                try:
                    doc = json.loads(path.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if _norm(doc.get("scene", path.stem)) == _norm(name):
                    found = (path, doc)
                    break
            if found is None:
                raise Scene3DError(f"scene_introuvable:{name}")
            target, doc = found
        else:
            try:
                doc = json.loads(target.read_text(encoding="utf-8"))
            except Exception as exc:  # noqa: BLE001
                raise Scene3DError(f"scene_corrompue:{name}") from exc
        state = self.store.load_document(doc, scene_name=doc.get("scene") or name)
        return {"ok": True, "scene": state["scene"], "objects": len(state["objects"]), "state": state}

    def list_scenes(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted(self.directory.glob("*.json")):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            out.append(
                {
                    "name": doc.get("scene") or path.stem,
                    "file": path.name,
                    "objects": len(doc.get("objects") or []),
                    "mode": doc.get("mode", "lab"),
                }
            )
        return out

    def delete_scene(self, name: str) -> bool:
        slug = self._slug(name)
        target = self.directory / f"{slug}.json"
        if target.exists():
            target.unlink()
            return True
        for path in self.directory.glob("*.json"):
            try:
                doc = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if _norm(doc.get("scene", path.stem)) == _norm(name):
                path.unlink()
                return True
        return False
