"""Vérifie caméra, micro et modèle de landmarks sans rien enregistrer sur disque.

Usage : .venv\\Scripts\\python.exe scripts\\verifier_peripheriques.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import sounddevice as sd  # noqa: E402

from stanley.config import HAND_LANDMARKER_MODEL, VisionSettings, load_env, load_settings  # noqa: E402
from stanley.vision.capture import CameraCapture  # noqa: E402
from stanley.vision.landmarks import HandLandmarkerWrapper  # noqa: E402


def check_camera() -> bool:
    print("=== Caméra ===")
    vs = load_settings().vision
    cam = CameraCapture(vs)
    if not cam.open():
        print("[ECHEC] aucune caméra accessible")
        return False
    print(f"[OK] caméra ouverte : backend={cam.backend_name} {cam.actual_width}x{cam.actual_height}")
    ok = True
    if not HAND_LANDMARKER_MODEL.exists():
        print("[ECHEC] modèle hand_landmarker.task absent (lance scripts/telecharger_modeles.py hand)")
        cam.close()
        return False
    landmarker = HandLandmarkerWrapper(vs)
    t0 = time.perf_counter()
    n = 30
    got = 0
    detected = 0
    for i in range(n):
        frame = cam.read()
        if frame is None:
            continue
        got += 1
        obs = landmarker.detect(frame, int((time.perf_counter() - t0) * 1000))
        if obs is not None:
            detected += 1
    dt = time.perf_counter() - t0
    landmarker.close()
    cam.close()
    print(f"[OK] {got}/{n} frames lues en {dt:.2f}s (~{got / dt:.1f} ips), modèle chargé, {detected} frame(s) avec main")
    print("     (aucune image n'a été enregistrée sur disque)")
    return got > 0 and ok


def check_micro() -> bool:
    print("=== Micro ===")
    try:
        devices = sd.query_devices()
    except Exception as exc:
        print(f"[ECHEC] énumération audio impossible : {exc}")
        return False
    try:
        default_in = sd.default.device[0]
    except Exception:
        default_in = None
    for i, d in enumerate(devices):
        if d.get("max_input_channels", 0) > 0:
            marker = " <- défaut" if i == default_in else ""
            print(f"  entrée {i}: {d['name']} ({d['max_input_channels']} can., {d['default_samplerate']:.0f} Hz){marker}")
    if default_in is None or default_in < 0:
        print("[ECHEC] aucun micro par défaut")
        return False
    try:
        sr = 16000
        rec = sd.rec(int(sr * 1.0), samplerate=sr, channels=1, dtype="float32", device=default_in)
        sd.wait()
        rms = float(np.sqrt(np.mean(rec**2)))
        peak = float(np.max(np.abs(rec)))
        print(f"[OK] micro accessible (défaut {default_in} : {devices[default_in]['name']})")
        print(f"     test 1 s : RMS={rms:.4f} pic={peak:.3f} (aucun fichier audio écrit)")
        return True
    except Exception as exc:
        print(f"[ECHEC] enregistrement impossible : {exc}")
        return False


def main() -> int:
    load_env()
    ok_cam = check_camera()
    ok_mic = check_micro()
    print()
    print(f"RESULTAT : caméra={'OK' if ok_cam else 'ECHEC'} micro={'OK' if ok_mic else 'ECHEC'}")
    return 0 if ok_cam and ok_mic else 1


if __name__ == "__main__":
    raise SystemExit(main())
