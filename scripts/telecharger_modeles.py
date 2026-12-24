"""Télécharge les modèles IA locaux nécessaires à Stanley.

Usage :
    .venv\\Scripts\\python.exe scripts\\telecharger_modeles.py [hand] [piper] [vosk] [whisper]

Sans argument : télécharge tout.
"""

from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

HAND_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_PATH = MODELS / "hand_landmarker.task"

PIPER_DIR = MODELS / "piper"
PIPER_VOICE = "fr_FR-siwis-medium"
PIPER_BASE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/fr/fr_FR/siwis/medium/"
)

VOSK_DIR = MODELS / "vosk"
VOSK_MODEL = "vosk-model-small-fr-0.22"
VOSK_URL = f"https://alphacephei.com/vosk/models/{VOSK_MODEL}.zip"

WHISPER_DIR = MODELS / "whisper"
WHISPER_MODEL = "small"


def _download(url: str, dest: Path, min_bytes: int = 10_000) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"[ok] deja present : {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} Mo)")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"[..] telechargement {url}")
    with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    if tmp.stat().st_size < min_bytes:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"Fichier trop petit : {url}")
    tmp.replace(dest)
    print(f"[ok] {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} Mo)")


def download_hand() -> None:
    _download(HAND_URL, HAND_PATH)


FACE_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_detector/"
    "blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
FACE_PATH = MODELS / "blaze_face_short_range.tflite"


def download_face() -> None:
    _download(FACE_URL, FACE_PATH, min_bytes=100_000)


def download_piper() -> None:
    _download(PIPER_BASE_URL + f"{PIPER_VOICE}.onnx", PIPER_DIR / f"{PIPER_VOICE}.onnx", min_bytes=1_000_000)
    _download(PIPER_BASE_URL + f"{PIPER_VOICE}.onnx.json", PIPER_DIR / f"{PIPER_VOICE}.onnx.json", min_bytes=100)


def download_vosk() -> None:
    target = VOSK_DIR / VOSK_MODEL / "conf" / "model.conf"
    if target.exists():
        print(f"[ok] deja present : {(VOSK_DIR / VOSK_MODEL).relative_to(ROOT)}")
        return
    archive = VOSK_DIR / f"{VOSK_MODEL}.zip"
    _download(VOSK_URL, archive, min_bytes=1_000_000)
    print("[..] extraction du modele Vosk...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(VOSK_DIR)
    archive.unlink(missing_ok=True)
    print(f"[ok] {(VOSK_DIR / VOSK_MODEL).relative_to(ROOT)}")


def download_whisper() -> None:
    dest = WHISPER_DIR / WHISPER_MODEL
    if (dest / "model.bin").exists():
        size = sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()) / 1e6
        print(f"[ok] deja present : {dest.relative_to(ROOT)} ({size:.1f} Mo)")
        return
    from faster_whisper.utils import download_model

    print(f"[..] telechargement faster-whisper '{WHISPER_MODEL}'...")
    dest.mkdir(parents=True, exist_ok=True)
    download_model(WHISPER_MODEL, output_dir=str(dest))
    print(f"[ok] {dest.relative_to(ROOT)}")


TASKS = {
    "hand": download_hand,
    "face": download_face,
    "piper": download_piper,
    "vosk": download_vosk,
    "whisper": download_whisper,
}


def main(argv: list[str]) -> None:
    tasks = [t.lower() for t in argv] or list(TASKS)
    failures = 0
    for task in tasks:
        fn = TASKS.get(task)
        if fn is None:
            print(f"[warn] tache inconnue : {task}")
            continue
        try:
            fn()
        except Exception as exc:
            failures += 1
            print(f"[erreur] {task} : {exc}")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1:])
