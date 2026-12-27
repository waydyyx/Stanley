"""Télécharge les 6 modèles requis par ComfyUI + TRELLIS.2 + SDXL-Turbo (~14.8 Go).

Reprise automatique (.part + HTTP Range) en cas de coupure.
Usage :
    .venv\\Scripts\\python.exe scripts\\telecharger_modeles_comfy.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx

COMFY_URL = os.environ.get("STANLEY_COMFY_URL", "http://127.0.0.1:8188").rstrip("/")

MODELS: list[tuple[str, str, str]] = [
    (
        "background_removal",
        "birefnet.safetensors",
        "https://huggingface.co/Comfy-Org/BiRefNet/resolve/main/background_removal/birefnet.safetensors",
    ),
    (
        "vae",
        "trellis_2_texture_vae_bf16.safetensors",
        "https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/vae/trellis_2_texture_vae_bf16.safetensors",
    ),
    (
        "vae",
        "trellis_2_shape_vae_bf16.safetensors",
        "https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/vae/trellis_2_shape_vae_bf16.safetensors",
    ),
    (
        "clip_vision",
        "dino_v3_L_naf_fp32.safetensors",
        "https://huggingface.co/Comfy-Org/Pixal3D/resolve/main/clip_vision/dino_v3_L_naf_fp32.safetensors",
    ),
    (
        "diffusion_models",
        "trellis_2_int8_convrot.safetensors",
        "https://huggingface.co/Comfy-Org/TRELLIS.2/resolve/main/diffusion_models/trellis_2_int8_convrot.safetensors",
    ),
    (
        "checkpoints",
        "sd_xl_turbo_1.0_fp16.safetensors",
        "https://huggingface.co/stabilityai/sdxl-turbo/resolve/main/sd_xl_turbo_1.0_fp16.safetensors",
    ),
]


def resolve_models_root() -> Path:
    try:
        r = httpx.get(f"{COMFY_URL}/internal/folder_paths", timeout=3.0)
        if r.status_code == 200:
            ckpts = r.json().get("checkpoints") or []
            if ckpts:
                return Path(ckpts[0]).parent
    except Exception:
        pass
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    shared = local_app / "Comfy-Desktop" / "ComfyUI-Shared" / "models"
    if shared.parent.exists():
        return shared
    raise SystemExit("Dossier ComfyUI introuvable. Lance ComfyUI Desktop d'abord.")


def download_one(dest: Path, url: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"[OK] Déjà présent : {dest.name} ({dest.stat().st_size / (1024**3):.2f} Go)")
        return
    part = dest.with_suffix(dest.suffix + ".part")
    existing = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
    print(f"[DL] {dest.name} ...")
    with httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30.0, read=120.0)) as client:
        with client.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416:
                part.replace(dest)
                return
            if existing > 0 and resp.status_code != 206:
                existing = 0
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0)) + existing
            done = existing
            mode = "ab" if existing > 0 else "wb"
            last_pct = -1
            with open(part, mode) as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    done += len(chunk)
                    if total > 0:
                        pct = int(done * 100 / total)
                        if pct != last_pct:
                            last_pct = pct
                            sys.stdout.write(
                                f"\r  {dest.name}: {pct:3d}% ({done / (1024**3):.2f} / {total / (1024**3):.2f} Go)"
                            )
                            sys.stdout.flush()
    print()
    part.replace(dest)
    print(f"[OK] {dest}")


def main() -> None:
    root = resolve_models_root()
    print(f"Dossier modèles ComfyUI : {root}")
    for subdir, filename, url in MODELS:
        download_one(root / subdir / filename, url)
    print("\nTous les modèles TRELLIS.2 + SDXL-Turbo sont prêts.")


if __name__ == "__main__":
    main()
