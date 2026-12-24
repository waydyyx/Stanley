"""Création de modèles 3D : assemblage procédural, adaptateurs et image→relief.

Honnêteté technique :
- un LLM texte ne produit pas directement de la géométrie complexe. Ici le
  modèle choisit un **assemblage procédural de primitives** (templates ou
  prompt interprété localement) ;
- un backend spécialisé (texte→3D / image→3D) peut être branché via les
  variables ``STANLEY_3D_GEN_URL`` (service HTTP local) ou
  ``STANLEY_3D_GEN_CMD``. Sans backend configuré, l'adaptateur le déclare
  explicitement indisponible ;
- l'image→3D intégrée est une **reconstruction estimée en relief 2.5D** à
  partir des pixels visibles (grille de boîtes colorées + profondeur devinée
  par luminance). Aucune face cachée n'est inventée ni prétendue réelle.
"""

from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .models import build_extra_details, validate_model_definition
from .store import COLOR_NAMES, PRIMITIVES, Scene3DError, SceneStore, _norm


@dataclass
class GeneratedModel:
    ok: bool
    method: str
    template: str | None = None
    objects: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""
    error: str | None = None
    estimated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "method": self.method,
            "template": self.template,
            "objects": self.objects,
            "note": self.note,
            "error": self.error,
            "estimated": self.estimated,
        }


class GenerationBackend:
    name = "base"

    def available(self) -> bool:
        return False

    def status(self) -> dict[str, Any]:
        return {"name": self.name, "available": self.available()}

    def generate_text(self, prompt: str) -> GeneratedModel:  # pragma: no cover - interface
        raise NotImplementedError

    def generate_image(self, image_bgr: np.ndarray, prompt: str = "") -> GeneratedModel:  # pragma: no cover
        raise NotImplementedError


class ProceduralBackend(GenerationBackend):
    """Interprète un prompt vers un template ou une composition de primitives."""

    name = "procedural_assembly"

    TEMPLATE_KEYWORDS = (
        ("robot", ("robot", "automate", "androide", "mecha", "ia")),
        ("maison", ("maison", "house", "batiment", "chalet", "cabane", "villa")),
        ("bonhomme", ("bonhomme", "personnage", "personne", "humain", "person", "human", "garcon", "fille", "homme", "femme")),
        ("piscine", ("piscine", "pool", "bassin")),
        ("chaise", ("chaise", "chair", "siège", "siege", "fauteuil")),
        ("table", ("table", "bureau", "établi", "etabli")),
        ("arbre", ("arbre", "tree", "sapin", "plante", "vegetal", "végétal")),
    )

    def available(self) -> bool:
        return True

    def _infer_template(self, prompt: str) -> str | None:
        low = _norm(prompt)
        for template, keywords in self.TEMPLATE_KEYWORDS:
            if any(_norm(k) in low for k in keywords):
                return template
        return None

    def _infer_color(self, prompt: str) -> str | None:
        low = _norm(prompt)
        for name, hexv in COLOR_NAMES.items():
            if name in low:
                return hexv
        return None

    def _infer_primitive(self, prompt: str) -> str | None:
        low = _norm(prompt)
        mapping = (
            ("sphere", ("sphere", "balle", "ballon", "boule", "planete", "planète")),
            ("cylinder", ("cylindre", "colonnes", "colonne", "tube", "pilier", "baril")),
            ("cone", ("cone", "cône", "pyramide", "pointe", "toit")),
            ("plane", ("plan", "sol", "plateau", "plaque")),
            ("torus", ("tore", "anneau", "donut", "cercle")),
            ("box", ("cube", "boite", "boîte", "carre", "carré", "bloc", "mur", "brique")),
        )
        for kind, words in mapping:
            if any(_norm(w) in low for w in words):
                return kind
        return None

    def generate_text(self, prompt: str) -> GeneratedModel:
        template = self._infer_template(prompt)
        color = self._infer_color(prompt)
        if template:
            return GeneratedModel(
                ok=True,
                method=self.name,
                template=template,
                note=(
                    f"Assemblage procédural « {template} » de primitives, pas une génération 3D par IA. "
                    "Le modèle est modifiable objet par objet dans la scène."
                ),
            )
        kind = self._infer_primitive(prompt)
        if kind is None:
            # Composition par défaut : socle + volume + sommet, explicitement procédurale.
            parts = [
                {"kind": "box", "name": "socle", "position": [0.0, 0.15, 0.0], "size": [1.6, 0.3, 1.2], "color": color or "#475569"},
                {"kind": "box", "name": "volume", "position": [0.0, 0.9, 0.0], "size": [1.0, 1.2, 0.9], "color": color or "#3fe3ff"},
                {"kind": "sphere", "name": "sommet", "position": [0.0, 1.75, 0.0], "size": [0.5, 0.5, 0.5], "color": "#f5f5f7"},
            ]
            return GeneratedModel(
                ok=True,
                method=self.name,
                template="composition",
                objects=parts,
                note="Composition procédurale générique (primitives) faute de template exact reconnu.",
            )
        size = [1.2, 1.2, 1.2]
        position = [0.0, 0.6, 0.0]
        return GeneratedModel(
            ok=True,
            method=self.name,
            template=kind,
            objects=[
                {
                    "kind": kind,
                    "name": f"{kind}_procedural",
                    "position": position,
                    "size": size,
                    "color": color or "#3fe3ff",
                }
            ],
            note=f"Primitive « {kind} » dimensionnée procéduralement à partir du prompt.",
        )

    def generate_image(self, image_bgr: np.ndarray, prompt: str = "") -> GeneratedModel:
        result = reconstruct_image(image_bgr, prompt=prompt)
        return GeneratedModel(
            ok=result.get("ok", False),
            method="image_relief_2_5d",
            template="relief",
            objects=result.get("objects", []),
            note=result.get("note", ""),
            error=result.get("error"),
            estimated=True,
        )


class AdapterBackend(GenerationBackend):
    """Adaptateur pour moteur spécialisé texte→3D externe (optionnel).

    Variables d'environnement :
    - ``STANLEY_3D_GEN_CMD`` : commande locale recevant le prompt JSON sur stdin
      et renvoyant ``{"objects": [...]}`` ou ``{"gltf_url": "..."}`` sur stdout.
    - ``STANLEY_3D_GEN_URL`` : endpoint HTTP local POST JSON.

    Non configuré par défaut : l'adaptateur reste honnêtement indisponible.
    """

    name = "external_adapter"

    def __init__(self) -> None:
        self.cmd = os.environ.get("STANLEY_3D_GEN_CMD", "").strip()
        self.url = os.environ.get("STANLEY_3D_GEN_URL", "").strip()

    def available(self) -> bool:
        return bool(self.cmd or self.url)

    def status(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "available": self.available(),
            "mode": "cmd" if self.cmd else ("http" if self.url else "non_configure"),
            "note": "Brancher un moteur texte→3D/image→3D spécialisé via STANLEY_3D_GEN_CMD ou STANLEY_3D_GEN_URL.",
        }

    def generate_text(self, prompt: str) -> GeneratedModel:
        if not self.available():
            return GeneratedModel(
                ok=False,
                method=self.name,
                error="adaptateur_non_configure",
                note="Aucun moteur 3D spécialisé configuré. Utilise l'assemblage procédural.",
            )
        try:
            if self.cmd:
                proc = subprocess.run(
                    self.cmd,
                    input=json.dumps({"prompt": prompt, "mode": "text_to_3d"}),
                    text=True,
                    capture_output=True,
                    shell=True,
                    timeout=120,
                    check=False,
                )
                if proc.returncode != 0:
                    return GeneratedModel(ok=False, method=self.name, error="moteur_3d_echec")
                data = json.loads(proc.stdout.strip().splitlines()[-1])
            else:
                import requests

                resp = requests.post(
                    self.url,
                    json={"prompt": prompt, "mode": "text_to_3d"},
                    timeout=120,
                )
                resp.raise_for_status()
                data = resp.json()
            objects = data.get("objects") if isinstance(data, dict) else None
            if not isinstance(objects, list):
                return GeneratedModel(ok=False, method=self.name, error="reponse_moteur_invalide")
            return GeneratedModel(
                ok=True,
                method=self.name,
                template=str(data.get("template") or "externe"),
                objects=objects,
                note="Modèle produit par un adaptateur 3D spécialisé externe.",
            )
        except Exception as exc:  # noqa: BLE001
            return GeneratedModel(ok=False, method=self.name, error=f"moteur_3d_erreur:{exc}")

    def generate_image(self, image_bgr: np.ndarray, prompt: str = "") -> GeneratedModel:
        if not self.available():
            return GeneratedModel(
                ok=False,
                method=self.name,
                error="adaptateur_non_configure",
                note="Aucun moteur image→3D spécialisé configuré.",
            )
        # L'adaptateur externe n'est pas branché dans cette version : on le dit.
        return GeneratedModel(
            ok=False,
            method=self.name,
            error="image_vers_3d_externe_non_implemente",
            note="Adaptateur externe non implémenté pour image→3D ; relief 2.5D local disponible.",
        )


def reconstruct_image(
    image_bgr: np.ndarray,
    *,
    prompt: str = "",
    grid_cols: int = 6,
    grid_rows: int = 6,
    max_depth_m: float = 0.35,
) -> dict[str, Any]:
    """Reconstruction estimée 2.5D : grille de boîtes colorées issues de l'image.

    Honnête : ne voit que la face visible, pas de vrai volume caché. Le relief
    (profondeur de chaque cellule) est une heuristique de luminance.
    """
    if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
        return {"ok": False, "error": "image_vide", "objects": [], "note": ""}
    try:
        import cv2

        if image_bgr.ndim == 2:
            bgr = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
        elif image_bgr.shape[2] == 4:
            bgr = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
        else:
            bgr = image_bgr
        h, w = bgr.shape[:2]
        cols, rows = max(2, min(12, int(grid_cols))), max(2, min(12, int(grid_rows)))
        # Recadrage centré carré pour éviter les déformations.
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        square = bgr[y0 : y0 + side, x0 : x0 + side]
        small = cv2.resize(square, (cols, rows), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(square, cv2.COLOR_BGR2GRAY)
        small_gray = cv2.resize(gray, (cols, rows), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        # Seuil de fond : les cellules proches de la couleur des coins sont ignorées.
        corners = np.concatenate(
            [small[0, 0], small[0, -1], small[-1, 0], small[-1, -1]]
        ).astype(np.float32)
        bg = corners.reshape(4, 3).mean(axis=0)
        total_w = 2.4
        cell = total_w / cols
        objects: list[dict[str, Any]] = []
        for r in range(rows):
            for c in range(cols):
                color = small[r, c].astype(np.float32)
                if float(np.linalg.norm(color - bg)) < 28.0:
                    continue
                b, g, rr = [int(max(0, min(255, v))) for v in color]
                hex_color = f"#{rr:02x}{g:02x}{b:02x}"
                lum = float(small_gray[r, c])
                depth = round(0.06 + lum * max_depth_m, 3)
                objects.append(
                    {
                        "kind": "box",
                        "name": f"relief_{r}_{c}",
                        "position": [
                            round(-total_w / 2 + (c + 0.5) * cell, 3),
                            round(total_w / 2 - (r + 0.5) * cell, 3),
                            round(depth / 2.0, 3),
                        ],
                        "size": [round(cell * 0.96, 3), round(cell * 0.96, 3), round(depth, 3)],
                        "color": hex_color,
                        "material": {"roughness": 0.75, "metalness": 0.05},
                    }
                )
        if not objects:
            return {
                "ok": False,
                "error": "image_sans_contraste",
                "objects": [],
                "note": "Aucune zone distincte du fond détectée ; impossible de proposer un relief.",
            }
        return {
            "ok": True,
            "objects": objects[:96],
            "note": (
                "Reconstruction estimée en relief 2.5D depuis les pixels visibles de l'image "
                f"({cols}×{rows} cellules, profondeur heuristique par luminance). "
                "Ce n'est pas un modèle 3D complet : les faces cachées et la vraie profondeur ne sont pas connues."
            ),
            "cols": cols,
            "rows": rows,
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"reconstruction_impossible:{exc}", "objects": [], "note": ""}


def decode_image_base64(data: str, *, max_bytes: int = 8 * 1024 * 1024) -> np.ndarray:
    """Décode une image base64/data-URL en mémoire (jamais écrite sur disque)."""
    raw = (data or "").strip()
    if not raw:
        raise Scene3DError("image_manquante")
    if "," in raw and raw[:64].lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        blob = base64.b64decode(raw, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise Scene3DError("image_base64_invalide") from exc
    if len(blob) > max_bytes:
        raise Scene3DError("image_trop_volumineuse")
    try:
        from PIL import Image

        img = Image.open(io.BytesIO(blob)).convert("RGB")
        rgb = np.asarray(img)
        return rgb[:, :, ::-1].copy()
    except Exception as exc:  # noqa: BLE001
        raise Scene3DError(f"image_illisible:{exc}") from exc


class GenerationService:
    """Orchestre procédural d'abord, adaptateur spécialisé si disponible."""

    def __init__(self, store: SceneStore) -> None:
        self.store = store
        self.procedural = ProceduralBackend()
        self.adapter = AdapterBackend()
        self._lock = threading.Lock()

    def status(self) -> dict[str, Any]:
        return {
            "procedural": self.procedural.status(),
            "adapter": self.adapter.status(),
            "honesty": (
                "Le LLM ne génère pas de géométrie complexe directement : assemblages procéduraux "
                "ou adaptateur spécialisé configuré explicitement."
            ),
        }

    def generate_text(
        self,
        prompt: str,
        *,
        name: str | None = None,
        position: Any = None,
        rotation: Any = None,
        scale: Any = None,
        color: str | None = None,
        use_adapter: bool = False,
    ) -> dict[str, Any]:
        text = (prompt or "").strip()
        if not text:
            raise Scene3DError("prompt_manquant")
        chosen = None
        if use_adapter and self.adapter.available():
            chosen = self.adapter.generate_text(text)
            if not chosen.ok:
                chosen = None
        if chosen is None:
            chosen = self.procedural.generate_text(text)
        created: dict[str, Any] = {"objects": [], "children": []}
        if chosen.template and chosen.method == "procedural_assembly" and not chosen.objects:
            created = self.store.create_procedural_model(
                chosen.template,
                name=name,
                position=position,
                rotation=rotation,
                scale=scale,
                color=color,
            )
        else:
            with self.store._lock:  # noqa: SLF001 - opération atomique multi-objets
                self.store._push_undo_locked()  # noqa: SLF001
                # Groupe pivot si plusieurs pièces.
                if len(chosen.objects) > 1:
                    grp_name = name or f"modele_{chosen.template or 'procedural'}"
                    mat = self.store._default_material(color or "#3fe3ff")  # noqa: SLF001
                    group = self.store._new_object_locked(  # noqa: SLF001
                        {
                            "kind": "group",
                            "name": grp_name,
                            "position": list(position) if position is not None else [0.0, 0.0, 0.0],
                            "rotation": list(rotation) if rotation is not None else [0.0, 0.0, 0.0],
                            "scale": list(scale) if scale is not None else [1.0, 1.0, 1.0],
                            "size": [1.0, 1.0, 1.0],
                            "material": mat,
                            "template": chosen.template,
                            "note": chosen.note,
                        }
                    )
                    created["group"] = group
                    for idx, part in enumerate(chosen.objects):
                        kind = str(part.get("kind", "box"))
                        if kind not in PRIMITIVES:
                            kind = "box"
                        pmat = self.store._default_material(  # noqa: SLF001
                            part.get("color") or color or "#3fe3ff", **(part.get("material") or {})
                        )
                        child = self.store._new_object_locked(  # noqa: SLF001
                            {
                                "kind": kind,
                                "name": f"{grp_name}_{part.get('name', idx)}"[:80],
                                "parent_id": group["id"],
                                "position": part.get("position", [0.0, 0.0, 0.0]),
                                "rotation": part.get("rotation", [0.0, 0.0, 0.0]),
                                "scale": part.get("scale", [1.0, 1.0, 1.0]),
                                "size": part.get("size", [1.0, 1.0, 1.0]),
                                "material": pmat,
                                "note": chosen.note,
                            }
                        )
                        created["children"].append(child)
                    self.store._selected_id = group["id"]  # noqa: SLF001
                else:
                    part = chosen.objects[0]
                    pmat = self.store._default_material(  # noqa: SLF001
                        part.get("color") or color or "#3fe3ff", **(part.get("material") or {})
                    )
                    obj = self.store._new_object_locked(  # noqa: SLF001
                        {
                            "kind": part.get("kind", "box"),
                            "name": name or part.get("name") or "modele_procedural",
                            "position": position if position is not None else part.get("position", [0.0, 0.0, 0.0]),
                            "rotation": rotation if rotation is not None else part.get("rotation", [0.0, 0.0, 0.0]),
                            "scale": scale if scale is not None else part.get("scale", [1.0, 1.0, 1.0]),
                            "size": part.get("size", [1.0, 1.0, 1.0]),
                            "material": pmat,
                            "note": chosen.note,
                        }
                    )
                    created["objects"].append(obj)
                    self.store._selected_id = obj["id"]  # noqa: SLF001
                state = self.store.state()
            self.store._commit("generate_3d_model")  # noqa: SLF001
            created["state"] = state
        return {
            "ok": True,
            "method": chosen.method,
            "template": chosen.template,
            "objects": [o for o in created.get("objects", [])],
            "group": created.get("group"),
            "children": created.get("children", []),
            "state": self.store.state(),
            "note": chosen.note,
            "estimated": chosen.estimated,
            "model_3d_genere_par_ia": chosen.method == "external_adapter",
        }

    def generate_from_definition(
        self,
        definition: Any,
        *,
        name: str | None = None,
        position: Any = None,
        rotation: Any = None,
        scale: Any = None,
        color: str | None = None,
    ) -> dict[str, Any]:
        """Valide une définition JSON fournie par l'IA puis construit le groupe."""
        report = validate_model_definition(definition)
        if not report["valid"]:
            raise Scene3DError("definition_invalide:" + ";".join(report["errors"][:5]))
        created = self.store.create_model_from_definition(
            definition, name=name, position=position, rotation=rotation, scale=scale, color=color
        )
        created["validation"] = {
            "errors": report["errors"],
            "warnings": report["warnings"],
            "intersections": report["intersections"],
            "part_count": report["part_count"],
        }
        return created

    def add_details(
        self,
        *,
        name: Any = None,
        id: Any = None,
        template: str | None = None,
    ) -> dict[str, Any]:
        """Ajoute des détails à un groupe existant sans le recréer."""
        with self.store._lock:  # noqa: SLF001
            group = self.store._find_one_locked({"name": name, "id": id}, required=True)  # noqa: SLF001
            tpl = (template or group.get("template") or "").strip().lower()
            if not build_extra_details(tpl, set()):
                raise Scene3DError(f"details_non_disponibles:{tpl or 'inconnu'}")
        return self.store.add_model_details(template=tpl, name=name, id=id)

    def generate_from_image(
        self,
        image_b64: str,
        *,
        prompt: str = "",
        name: str | None = None,
        position: Any = None,
        use_adapter: bool = False,
        cols: int = 6,
        rows: int = 6,
    ) -> dict[str, Any]:
        image = decode_image_base64(image_b64)
        if use_adapter and self.adapter.available():
            result = self.adapter.generate_image(image, prompt)
            if result.ok and result.objects:
                return self._insert_objects(result.objects, name=name or "image_3d", note=result.note)
        reconstruction = reconstruct_image(image, prompt=prompt, grid_cols=cols, grid_rows=rows)
        if not reconstruction.get("ok"):
            raise Scene3DError(str(reconstruction.get("error") or "reconstruction_impossible"))
        return self._insert_objects(
            reconstruction["objects"],
            name=name or "image_relief",
            position=position,
            note=reconstruction["note"],
            estimated=True,
        )

    def _insert_objects(
        self,
        parts: list[dict[str, Any]],
        *,
        name: str,
        position: Any = None,
        note: str = "",
        estimated: bool = False,
    ) -> dict[str, Any]:
        with self.store._lock:  # noqa: SLF001
            self.store._push_undo_locked()  # noqa: SLF001
            mat = self.store._default_material("#3fe3ff")  # noqa: SLF001
            grp = self.store._new_object_locked(  # noqa: SLF001
                {
                    "kind": "group",
                    "name": name[:80],
                    "position": list(position) if position is not None else [0.0, 0.0, 0.0],
                    "rotation": [0.0, 0.0, 0.0],
                    "scale": [1.0, 1.0, 1.0],
                    "size": [1.0, 1.0, 1.0],
                    "material": mat,
                    "template": "image_relief" if estimated else "externe",
                    "note": note,
                }
            )
            children = []
            for idx, part in enumerate(parts[:120]):
                kind = str(part.get("kind", "box"))
                if kind not in PRIMITIVES:
                    kind = "box"
                pmat = self.store._default_material(  # noqa: SLF001
                    part.get("color") or "#3fe3ff", **(part.get("material") or {})
                )
                child = self.store._new_object_locked(  # noqa: SLF001
                    {
                        "kind": kind,
                        "name": f"{name}_{part.get('name', idx)}"[:80],
                        "parent_id": grp["id"],
                        "position": part.get("position", [0.0, 0.0, 0.0]),
                        "rotation": part.get("rotation", [0.0, 0.0, 0.0]),
                        "scale": part.get("scale", [1.0, 1.0, 1.0]),
                        "size": part.get("size", [0.2, 0.2, 0.2]),
                        "material": pmat,
                        "note": note,
                    }
                )
                children.append(child)
            self.store._selected_id = grp["id"]  # noqa: SLF001
            state = self.store.state()
        self.store._commit("generate_from_image")  # noqa: SLF001
        return {
            "ok": True,
            "method": "image_relief_2_5d" if estimated else "external_adapter",
            "estimated": True,
            "group": grp,
            "children": children,
            "state": state,
            "note": note,
            "avertissement": (
                "Reconstruction estimée à partir des pixels visibles uniquement ; "
                "aucune donnée de profondeur réelle ni faces cachées."
            ),
        }
