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

import atexit
import base64
import concurrent.futures
import io
import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from ..config import DATA_DIR
from .models import build_extra_details, validate_model_definition
from .store import COLOR_NAMES, PRIMITIVES, Scene3DError, SceneStore, _norm


def _safe_glb_name(hint: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", (hint or "model").strip()).strip("_")[:48] or "model"
    return f"{slug}_{int(time.time() * 1000)}.glb"


def _discover_comfy_launch(port: int, host: str = "127.0.0.1") -> tuple[list[str], Path] | None:
    """Détecte l'installation ComfyUI Desktop et construit la commande headless."""
    configured = os.environ.get("STANLEY_COMFY_DIR", "").strip()
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    root = Path(configured) if configured else (local_app / "Comfy-Desktop" / "ComfyUI-Installs" / "ComfyUI")
    py = root / "ComfyUI" / ".venv" / "Scripts" / "python.exe"
    main_py = root / "ComfyUI" / "main.py"
    if not py.is_file() or not main_py.is_file():
        return None
    cmd = [str(py), "-s", str(main_py), "--listen", host, "--port", str(port)]
    appdata = Path(os.environ.get("APPDATA", ""))
    yaml_dir = appdata / "Comfy Desktop" / "instance-model-paths"
    if yaml_dir.is_dir():
        yamls = sorted(yaml_dir.glob("*.yaml"), key=lambda p: p.stat().st_mtime, reverse=True)
        if yamls:
            cmd.extend(["--extra-model-paths-config", str(yamls[0])])
    shared = local_app / "Comfy-Desktop" / "ComfyUI-Shared"
    if shared.is_dir():
        cmd.extend(["--input-directory", str(shared / "input"), "--output-directory", str(shared / "output")])
    return cmd, root


def _build_comfy_trellis_graph(
    *,
    prompt: str = "",
    uploaded_image: str | None = None,
    seed: int | None = None,
    style: str | None = None,
    quality: str | None = None,
) -> dict[str, Any]:
    s = int(seed if seed is not None else (int(time.time() * 1000) & 0x7FFFFFFF))
    eff_quality = (quality or os.environ.get("STANLEY_3D_QUALITY", "fast")).strip().lower()
    if eff_quality == "high":
        steps, target_faces, uv_res, bg_res = 12, 25000, 1024, 1024
    else:
        steps, target_faces, uv_res, bg_res = 8, 10000, 512, 512

    eff_style = (style or os.environ.get("STANLEY_3D_STYLE", "anime_bpsr")).strip().lower()
    low_prompt = (prompt or "").lower()
    wants_realistic = eff_style == "realistic" or any(
        w in low_prompt for w in ("photorealistic", "réaliste", "realiste", "hyperrealistic")
    )

    graph: dict[str, Any] = {}
    if uploaded_image:
        graph["8"] = {"class_type": "LoadImage", "inputs": {"image": uploaded_image}}
        img_ref: list[Any] = ["8", 0]
    else:
        if wants_realistic:
            pos_text = (
                f"single 3d asset of {prompt}, full object centered, isolated on solid dark background, "
                "clean studio lighting, sharp geometric details, isometric three-quarter view"
            )
            neg_text = "text, watermark, blurry, cropped, multiple objects, cluttered background, frame, border"
        else:
            pos_text = (
                f"stylized anime 3d game asset of {prompt}, Blue Protocol Star Resonance art style, "
                "Wuthering Waves and Genshin Impact cel-shaded aesthetic, vibrant clean hand-painted anime textures, "
                "crisp silhouette, soft luminous studio lighting, full object centered, isolated on solid dark background, "
                "isometric three-quarter view"
            )
            neg_text = (
                "photorealistic, gritty photo, muddy colors, noisy grunge texture, dark murky lighting, "
                "text, watermark, blurry, cropped, multiple objects, cluttered background, frame, border"
            )
        graph.update(
            {
                "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_turbo_1.0_fp16.safetensors"}},
                "2": {"class_type": "CLIPTextEncode", "inputs": {"text": pos_text, "clip": ["1", 1]}},
                "3": {"class_type": "CLIPTextEncode", "inputs": {"text": neg_text, "clip": ["1", 1]}},
                "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 512, "height": 512, "batch_size": 1}},
                "5": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
                "6": {"class_type": "SDTurboScheduler", "inputs": {"model": ["1", 0], "steps": 1, "denoise": 1.0}},
                "7": {
                    "class_type": "SamplerCustom",
                    "inputs": {
                        "model": ["1", 0], "add_noise": True, "noise_seed": s, "cfg": 1.0,
                        "positive": ["2", 0], "negative": ["3", 0], "sampler": ["5", 0],
                        "sigmas": ["6", 0], "latent_image": ["4", 0],
                    },
                },
                "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["1", 2]}},
            }
        )
        img_ref = ["8", 0]
    graph.update(
        {
            "10": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": "birefnet.safetensors"}},
            "11": {"class_type": "RemoveBackground", "inputs": {"bg_removal_model": ["10", 0], "image": img_ref, "resolution": bg_res}},
            "12": {
                "class_type": "ImageCropToMask",
                "inputs": {
                    "images": img_ref, "masks": ["11", 0], "width": bg_res, "height": bg_res,
                    "pad_factor": 1.05, "grow_mask": 0, "background": "#000000",
                },
            },
            "13": {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": "dino_v3_L_naf_fp32.safetensors"}},
            "14": {"class_type": "Trellis2Conditioning", "inputs": {"clip_vision_model": ["13", 0], "image": ["12", 0]}},
            "15": {"class_type": "UNETLoader", "inputs": {"unet_name": "trellis_2_int8_convrot.safetensors", "weight_dtype": "default"}},
            "16": {"class_type": "VAELoader", "inputs": {"vae_name": "trellis_2_shape_vae_bf16.safetensors"}},
            "17": {"class_type": "VAELoader", "inputs": {"vae_name": "trellis_2_texture_vae_bf16.safetensors"}},
            "18": {"class_type": "EmptyTrellis2LatentStructure", "inputs": {"batch_size": 1}},
            "19": {"class_type": "CFGOverride", "inputs": {"model": ["15", 0], "cfg": 1.0, "start_percent": 0.667, "end_percent": 1.0}},
            "20": {"class_type": "RescaleCFG", "inputs": {"model": ["19", 0], "multiplier": 0.7}},
            "21": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["20", 0], "shift": 5.0}},
            "22": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["21", 0], "seed": s, "steps": steps, "cfg": 7.5, "sampler_name": "euler",
                    "scheduler": "normal", "positive": ["14", 0], "negative": ["14", 1],
                    "latent_image": ["18", 0], "denoise": 1.0,
                },
            },
            "23": {"class_type": "VaeDecodeStructureTrellis2", "inputs": {"samples": ["22", 0], "vae": ["16", 0], "resolution": "32"}},
            "24": {"class_type": "Trellis2ShapeStage", "inputs": {"positive": ["14", 0], "negative": ["14", 1], "voxel": ["23", 0]}},
            "25": {"class_type": "CFGOverride", "inputs": {"model": ["15", 0], "cfg": 1.0, "start_percent": 0.769, "end_percent": 1.0}},
            "26": {"class_type": "RescaleCFG", "inputs": {"model": ["25", 0], "multiplier": 0.5}},
            "27": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["26", 0], "seed": s + 1, "steps": steps, "cfg": 7.5, "sampler_name": "euler",
                    "scheduler": "normal", "positive": ["24", 0], "negative": ["24", 1],
                    "latent_image": ["24", 2], "denoise": 1.0,
                },
            },
            "30": {"class_type": "VaeDecodeShapeTrellis", "inputs": {"samples": ["27", 0], "vae": ["16", 0]}},
            "31": {"class_type": "Trellis2TextureStage", "inputs": {"positive": ["24", 0], "negative": ["24", 1], "shape_latent": ["27", 0]}},
            "32": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["15", 0], "seed": s + 3, "steps": steps, "cfg": 1.0, "sampler_name": "euler",
                    "scheduler": "normal", "positive": ["31", 0], "negative": ["31", 1],
                    "latent_image": ["31", 2], "denoise": 1.0,
                },
            },
            "33": {"class_type": "VaeDecodeTextureTrellis", "inputs": {"samples": ["32", 0], "vae": ["17", 0], "shape_subdivides": ["30", 1]}},
            "34": {"class_type": "DecimateMesh", "inputs": {"mesh": ["30", 0], "target_face_count": target_faces, "placement_mode": "midpoint"}},
            "35": {"class_type": "MeshSmoothNormals", "inputs": {"mesh": ["34", 0], "crease_angle": 180.0}},
            "36": {"class_type": "UnwrapMesh", "inputs": {"mesh": ["35", 0], "segmenter": "pec", "resolution": uv_res, "padding": 1, "weld_distance": 0.0002}},
            "37": {"class_type": "BakeTextureFromVoxel", "inputs": {"mesh": ["36", 0], "voxel_colors": ["33", 0], "reference_mesh": ["30", 0], "texture_size": uv_res}},
            "38": {"class_type": "ApplyTextureToMesh", "inputs": {"mesh": ["36", 0], "base_color": ["37", 0], "metallic": ["37", 1], "roughness": ["37", 2]}},
            "39": {"class_type": "SaveGLB", "inputs": {"mesh": ["38", 0], "filename_prefix": "3d/stanley"}},
        }
    )
    return graph


@dataclass
class GeneratedModel:
    ok: bool
    method: str
    template: str | None = None
    objects: list[dict[str, Any]] = field(default_factory=list)
    model_url: str | None = None
    note: str = ""
    error: str | None = None
    estimated: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "method": self.method,
            "template": self.template,
            "objects": self.objects,
            "model_url": self.model_url,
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
        # Avant « maison » : « village » contient le mot « villa ».
        ("village", ("village", "hameau", "bourg", "ville")),
        ("foret", ("forêt", "foret", "forest", "bosquet", "jungle")),
        ("montagne", ("montagne", "montagnes", "mountain", "mountains", "massif", "alpes", "colline", "volcan")),
        ("falaise", ("falaise", "cliff", "paroi rocheuse")),
        ("riviere", ("rivière", "riviere", "ruisseau", "river", "stream")),
        ("feu_de_camp", ("feu de camp", "campfire", "foyer")),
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
            if any(re.search(rf"\b{re.escape(_norm(k))}\b", low) for k in keywords):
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
            notes = {
                "village": "Village complet : six maisons détaillées, une rue pavée, une place, quatre arbres, un puits et des lampadaires.",
                "foret": "Forêt dense : quatorze arbres détaillés, sous-bois, rochers, fougères, champignons, falaise, rivière, sentier et feu de camp.",
                "montagne": "Montagne alpine détaillée : trois pics rocheux enneigés, éperon, crête arrière, plateau herbeux, éboulis et six sapins.",
                "falaise": "Falaise rocheuse en strates, avec rebords, fissures et éboulis au pied.",
                "riviere": "Rivière sinueuse avec eau, berges et galets.",
                "feu_de_camp": "Feu de camp avec foyer de pierres, bûches croisées et flammes lumineuses.",
            }
            note = notes.get(
                template,
                f"Assemblage procédural « {template} » de primitives, pas une génération 3D par IA. Le modèle est modifiable objet par objet dans la scène.",
            )
            return GeneratedModel(
                ok=True,
                method=self.name,
                template=template,
                note=note,
            )
        kind = self._infer_primitive(prompt)
        if kind is None:
            # Composition par défaut : socle + volume + sommet, explicitement procédurale.
            parts = [
                {"kind": "box", "name": "socle", "position": [0.0, 0.15, 0.0], "size": [1.6, 0.3, 1.2], "color": color or "#475569"},
                {"kind": "box", "name": "volume", "position": [0.0, 0.9, 0.0], "size": [1.0, 1.2, 0.9], "color": color or "#c5c24d"},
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
                    "color": color or "#c5c24d",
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

    def __init__(self, models_dir: Path | None = None) -> None:
        self.cmd = os.environ.get("STANLEY_3D_GEN_CMD", "").strip()
        self.url = os.environ.get("STANLEY_3D_GEN_URL", "").strip()
        self.comfy_url = os.environ.get("STANLEY_COMFY_URL", "").strip().rstrip("/")
        self.models_dir = Path(models_dir) if models_dir is not None else (DATA_DIR / "models3d")
        self._comfy_proc: subprocess.Popen[Any] | None = None
        self._comfy_log: Any = None
        self._comfy_lock = threading.Lock()
        self._autostart = os.environ.get("STANLEY_COMFY_AUTOSTART", "1").strip().lower() not in ("0", "false", "off", "no")
        atexit.register(self.stop_comfy)

    def stop_comfy(self) -> None:
        """Arrête proprement le ComfyUI headless lancé par Stanley (si actif)."""
        with self._comfy_lock:
            proc = self._comfy_proc
            self._comfy_proc = None
            log_fh = self._comfy_log
            self._comfy_log = None
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
        if log_fh is not None:
            try:
                log_fh.close()
            except Exception:  # noqa: BLE001
                pass

    def _comfy_is_up(self, client: Any) -> bool:
        try:
            r = client.get(f"{self.comfy_url}/system_stats", timeout=2.0)
            return r.status_code == 200
        except Exception:  # noqa: BLE001
            return False

    def _ensure_comfy_running(self, client: Any, *, timeout_s: float = 60.0) -> bool:
        if self._comfy_is_up(client):
            return True
        if not self._autostart:
            return False
        parsed = urlparse(self.comfy_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8188
        with self._comfy_lock:
            if self._comfy_is_up(client):
                return True
            proc = self._comfy_proc
            if proc is None or proc.poll() is not None:
                found = _discover_comfy_launch(port, host)
                if found is None:
                    return False
                cmd, cwd = found
                log_path = DATA_DIR / "logs" / "comfyui_autostart.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                log_fh = open(log_path, "ab")
                try:
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(cwd),
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except Exception:  # noqa: BLE001
                    log_fh.close()
                    return False
                self._comfy_proc = proc
                self._comfy_log = log_fh
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return False
            if self._comfy_is_up(client):
                return True
            time.sleep(1.0)
        return False

    def available(self) -> bool:
        return bool(self.cmd or self.url or self.comfy_url)

    def status(self) -> dict[str, Any]:
        mode = "comfyui_trellis2" if self.comfy_url else ("cmd" if self.cmd else ("http" if self.url else "non_configure"))
        return {
            "name": self.name,
            "available": self.available(),
            "mode": mode,
            "comfy_url": self.comfy_url or None,
            "note": "ComfyUI + TRELLIS.2 via STANLEY_COMFY_URL (ou moteur générique via STANLEY_3D_GEN_URL / STANLEY_3D_GEN_CMD).",
        }

    def _save_glb_bytes(self, blob: bytes, hint: str, *, max_bytes: int = 50 * 1024 * 1024) -> str:
        if not blob or len(blob) > max_bytes:
            raise Scene3DError("glb_taille_invalide")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        filename = _safe_glb_name(hint)
        (self.models_dir / filename).write_bytes(blob)
        return f"/api/scene3d/models/{filename}"

    def _parse_response(self, data: Any, hint: str) -> GeneratedModel:
        if not isinstance(data, dict):
            return GeneratedModel(ok=False, method=self.name, error="reponse_moteur_invalide")
        if isinstance(data.get("glb_base64"), str) and data["glb_base64"].strip():
            raw = data["glb_base64"].strip()
            if "," in raw and raw[:64].lower().startswith("data:"):
                raw = raw.split(",", 1)[1]
            blob = base64.b64decode(raw, validate=True)
            url = self._save_glb_bytes(blob, str(data.get("filename") or hint))
            return GeneratedModel(
                ok=True,
                method=self.name,
                template="glb_externe",
                model_url=url,
                note="Modèle GLB produit par le moteur 3D externe.",
            )
        if isinstance(data.get("glb_url"), str) and data["glb_url"].strip():
            target_url = data["glb_url"].strip()
            if target_url.startswith("/api/scene3d/models/"):
                return GeneratedModel(
                    ok=True,
                    method=self.name,
                    template="glb_externe",
                    model_url=target_url,
                    note="Modèle GLB produit par le moteur 3D externe.",
                )
            parsed = urlparse(target_url)
            if parsed.scheme not in ("http", "https") or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
                return GeneratedModel(ok=False, method=self.name, error="url_glb_non_locale")
            import requests

            dl = requests.get(target_url, timeout=60)
            dl.raise_for_status()
            url = self._save_glb_bytes(dl.content, str(data.get("filename") or hint))
            return GeneratedModel(
                ok=True,
                method=self.name,
                template="glb_externe",
                model_url=url,
                note="Modèle GLB importé depuis le moteur 3D local.",
            )
        objects = data.get("objects")
        if not isinstance(objects, list):
            return GeneratedModel(ok=False, method=self.name, error="reponse_moteur_invalide")
        return GeneratedModel(
            ok=True,
            method=self.name,
            template=str(data.get("template") or "externe"),
            objects=objects,
            note="Modèle produit par un adaptateur 3D spécialisé externe.",
        )

    def _invoke(self, payload: dict[str, Any], hint: str) -> GeneratedModel:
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
                    input=json.dumps(payload),
                    text=True,
                    capture_output=True,
                    shell=True,
                    timeout=180,
                    check=False,
                )
                if proc.returncode != 0:
                    return GeneratedModel(ok=False, method=self.name, error="moteur_3d_echec")
                data = json.loads(proc.stdout.strip().splitlines()[-1])
            else:
                import requests

                resp = requests.post(self.url, json=payload, timeout=180)
                resp.raise_for_status()
                data = resp.json()
            return self._parse_response(data, hint)
        except Exception as exc:  # noqa: BLE001
            return GeneratedModel(ok=False, method=self.name, error=f"moteur_3d_erreur:{exc}")

    def _unload_ollama_vram(self, client: Any) -> None:
        """Décharge les modèles Ollama locaux avant ComfyUI pour préserver la VRAM (10 Go)."""
        try:
            ollama_url = (os.environ.get("OLLAMA_URL") or "http://127.0.0.1:11434").strip().rstrip("/")
            op = urlparse(ollama_url)
            if op.scheme not in ("http", "https") or op.hostname not in ("127.0.0.1", "localhost", "::1"):
                return
            models: list[str] = []
            try:
                ps = client.get(f"{ollama_url}/api/ps", timeout=2.0)
                if ps.status_code == 200:
                    for item in (ps.json().get("models") or []):
                        name = str(item.get("name") or item.get("model") or "").strip()
                        if name and name not in models:
                            models.append(name)
            except Exception:  # noqa: BLE001
                pass
            configured = (os.environ.get("OLLAMA_MODEL") or "").strip()
            if configured and configured not in models:
                models.append(configured)
            for m in models:
                try:
                    client.post(f"{ollama_url}/api/generate", json={"model": m, "keep_alive": 0}, timeout=2.0)
                except Exception:  # noqa: BLE001
                    pass
        except Exception:  # noqa: BLE001
            pass

    def _run_comfy(self, *, prompt: str = "", png_bytes: bytes | None = None, hint: str = "model") -> GeneratedModel:
        import httpx

        parsed = urlparse(self.comfy_url)
        if parsed.scheme not in ("http", "https") or parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            return GeneratedModel(ok=False, method=self.name, error="comfy_url_non_locale")
        try:
            with httpx.Client(timeout=30.0) as client:
                if not self._ensure_comfy_running(client):
                    return GeneratedModel(
                        ok=False,
                        method=self.name,
                        error="comfy_indisponible",
                        note="ComfyUI ne répond pas et n'a pas pu démarrer automatiquement.",
                    )
                uploaded_name: str | None = None
                if png_bytes is not None:
                    up = client.post(
                        f"{self.comfy_url}/upload/image",
                        files={"image": (f"stanley_{int(time.time()*1000)}.png", png_bytes, "image/png")},
                        data={"overwrite": "true"},
                    )
                    up.raise_for_status()
                    uploaded_name = str(up.json().get("name") or "")
                    if not uploaded_name:
                        return GeneratedModel(ok=False, method=self.name, error="comfy_upload_echoue")

                self._unload_ollama_vram(client)
                graph = _build_comfy_trellis_graph(prompt=prompt, uploaded_image=uploaded_name)
                queued = client.post(f"{self.comfy_url}/prompt", json={"prompt": graph})
                if queued.status_code == 400:
                    detail = queued.text
                    if "value_not_in_list" in detail:
                        return GeneratedModel(
                            ok=False,
                            method=self.name,
                            error="modeles_comfy_manquants",
                            note="Modèles TRELLIS.2/SDXL-Turbo manquants dans ComfyUI. Lance scripts/telecharger_modeles_comfy.py.",
                        )
                    return GeneratedModel(ok=False, method=self.name, error="comfy_graphe_invalide", note=detail[:240])
                queued.raise_for_status()
                prompt_id = str(queued.json().get("prompt_id") or "")
                if not prompt_id:
                    return GeneratedModel(ok=False, method=self.name, error="comfy_sans_prompt_id")

                deadline = time.monotonic() + 300.0
                glb_entry: dict[str, Any] | None = None
                while time.monotonic() < deadline:
                    time.sleep(1.0)
                    hist = client.get(f"{self.comfy_url}/history/{prompt_id}").json()
                    if prompt_id not in hist:
                        continue
                    item = hist[prompt_id]
                    st = item.get("status") or {}
                    if st.get("status_str") == "error":
                        return GeneratedModel(ok=False, method=self.name, error="comfy_execution_erreur")
                    outputs = (item.get("outputs") or {}).get("39") or {}
                    for val in outputs.values():
                        if isinstance(val, list):
                            for entry in val:
                                if isinstance(entry, dict) and str(entry.get("filename", "")).lower().endswith(".glb"):
                                    glb_entry = entry
                                    break
                        if glb_entry:
                            break
                    if glb_entry or st.get("completed"):
                        break
                if not glb_entry:
                    return GeneratedModel(ok=False, method=self.name, error="comfy_timeout_ou_sans_glb")

                view = client.get(
                    f"{self.comfy_url}/view",
                    params={
                        "filename": glb_entry["filename"],
                        "subfolder": glb_entry.get("subfolder", ""),
                        "type": glb_entry.get("type", "output"),
                    },
                    timeout=60.0,
                )
                view.raise_for_status()
                url = self._save_glb_bytes(view.content, hint)
                return GeneratedModel(
                    ok=True,
                    method="comfyui_trellis2",
                    template="trellis2_glb",
                    model_url=url,
                    note="Modèle 3D GLB généré localement par ComfyUI + TRELLIS.2.",
                )
        except Exception as exc:  # noqa: BLE001
            return GeneratedModel(ok=False, method=self.name, error=f"comfy_indisponible:{exc}")

    def generate_text(self, prompt: str) -> GeneratedModel:
        if self.comfy_url:
            return self._run_comfy(prompt=prompt, hint=prompt)
        return self._invoke({"prompt": prompt, "mode": "text_to_3d"}, prompt)

    def generate_image(self, image_bgr: np.ndarray, prompt: str = "") -> GeneratedModel:
        if not self.available():
            return GeneratedModel(
                ok=False,
                method=self.name,
                error="adaptateur_non_configure",
                note="Aucun moteur image→3D spécialisé configuré.",
            )
        try:
            import cv2

            ok, buf = cv2.imencode(".png", image_bgr)
            if not ok:
                return GeneratedModel(ok=False, method=self.name, error="encodage_image_impossible")
            png_bytes = buf.tobytes()
            b64 = base64.b64encode(png_bytes).decode("ascii")
        except Exception as exc:  # noqa: BLE001
            return GeneratedModel(ok=False, method=self.name, error=f"encodage_image_erreur:{exc}")
        if self.comfy_url:
            return self._run_comfy(prompt=prompt, png_bytes=png_bytes, hint=prompt or "image")
        return self._invoke({"prompt": prompt, "image_base64": b64, "mode": "image_to_3d"}, prompt or "image")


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

    def __init__(self, store: SceneStore, models_dir: Path | None = None) -> None:
        self.store = store
        self.procedural = ProceduralBackend()
        self.adapter = AdapterBackend(models_dir=models_dir)
        self._lock = threading.Lock()
        self._bg_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="stanley-3d-gen"
        )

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
        async_swap: bool = False,
    ) -> dict[str, Any]:
        text = (prompt or "").strip()
        if not text:
            raise Scene3DError("prompt_manquant")
        # Placement immédiat (< 1 s) d'un aperçu puis remplacement par le vrai GLB anime en arrière-plan.
        if async_swap and self.adapter.available() and self.adapter.comfy_url:
            obj_name = name or re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")[:40] or "modele_ia"
            with self.store._lock:  # noqa: SLF001
                self.store._push_undo_locked()  # noqa: SLF001
                placeholder = self.store._new_object_locked(  # noqa: SLF001
                    {
                        "kind": "sphere",
                        "name": obj_name,
                        "position": list(position) if position is not None else [0.0, 0.8, 0.0],
                        "rotation": list(rotation) if rotation is not None else [0.0, 0.0, 0.0],
                        "scale": list(scale) if scale is not None else [1.0, 1.0, 1.0],
                        "size": [1.1, 1.1, 1.1],
                        "material": self.store._default_material(color or "#79cbdc", roughness=0.45),  # noqa: SLF001
                        "animation": {"kind": "rotate", "speed": 1.6, "amplitude": 0.25, "axis": "y"},
                        "note": "Génération 3D Blue Protocol en cours (~15-25 s)...",
                    }
                )
                placeholder_id = placeholder["id"]
                self.store._selected_id = placeholder_id  # noqa: SLF001
                state = self.store.state()
            self.store._commit("generate_3d_pending")  # noqa: SLF001

            def _finish_async() -> None:
                res = self.adapter.generate_text(text)
                with self.store._lock:  # noqa: SLF001
                    target = next(
                        (o for o in self.store._objects if o.get("id") == placeholder_id),  # noqa: SLF001
                        None,
                    )
                    if target is None:
                        return
                    if res.ok and res.model_url:
                        target["kind"] = "imported"
                        target["model_url"] = res.model_url
                        target["animation"] = {"kind": "none", "speed": 1.0, "amplitude": 0.25, "axis": "y"}
                        target["note"] = res.note
                    else:
                        target["animation"] = {"kind": "none", "speed": 1.0, "amplitude": 0.25, "axis": "y"}
                        target["note"] = f"Génération échouée ({res.error or 'erreur'})."
                self.store._commit("generate_3d_ready")  # noqa: SLF001

            self._bg_pool.submit(_finish_async)
            return {
                "ok": True,
                "method": "comfyui_trellis2_async",
                "pending": True,
                "template": "trellis2_glb",
                "objects": [placeholder],
                "group": None,
                "children": [],
                "state": state,
                "note": "Aperçu placé immédiatement ; le modèle 3D anime Blue Protocol arrive en arrière-plan (~15-25 s).",
                "estimated": False,
                "model_3d_genere_par_ia": True,
            }
        chosen = None
        if self.adapter.available() and (use_adapter or self.procedural._infer_template(text) is None):
            chosen = self.adapter.generate_text(text)
            if not chosen.ok:
                chosen = None
        if chosen is None:
            chosen = self.procedural.generate_text(text)
        if chosen.model_url:
            imported = self.store.add_imported_model(
                name or re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")[:40] or "modele_ia",
                chosen.model_url,
                position=position,
                rotation=rotation,
                scale=scale,
                color=color,
            )
            return {
                "ok": True,
                "method": chosen.method,
                "template": chosen.template,
                "model_url": chosen.model_url,
                "objects": [imported["object"]],
                "group": None,
                "children": [],
                "state": imported["state"],
                "note": chosen.note,
                "estimated": False,
                "model_3d_genere_par_ia": True,
            }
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
                    mat = self.store._default_material(color or "#c5c24d")  # noqa: SLF001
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
                            part.get("color") or color or "#c5c24d", **(part.get("material") or {})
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
                        part.get("color") or color or "#c5c24d", **(part.get("material") or {})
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
        if self.adapter.available():
            result = self.adapter.generate_image(image, prompt)
            if result.ok and result.model_url:
                imported = self.store.add_imported_model(
                    name or "image_3d",
                    result.model_url,
                    position=position,
                )
                return {
                    "ok": True,
                    "method": result.method,
                    "model_url": result.model_url,
                    "objects": [imported["object"]],
                    "state": imported["state"],
                    "note": result.note,
                    "estimated": False,
                    "model_3d_genere_par_ia": True,
                }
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
            mat = self.store._default_material("#c5c24d")  # noqa: SLF001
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
                    part.get("color") or "#c5c24d", **(part.get("material") or {})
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
