"""Vérification bout-en-bout de la chaîne vocale de Stanley (étape 2).

Micro (48 kHz) → faster-whisper (local) → assistant (local ou LLM) → Piper.

Étapes interactives, aucune donnée envoyée pour la transcription :
tout le traitement est local. Seule la réponse textuelle peut partir
vers un LLM distant (Groq → Gemini → Ollama) si la question n'est pas
une intention locale.

Usage :
    .venv\\Scripts\\python.exe scripts\\verifier_voix.py [--skip-llm] [--skip-tts]
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

from stanley.brain.assistant import Assistant  # noqa: E402
from stanley.bus import EventBus  # noqa: E402
from stanley.config import DB_PATH, VOSK_DIR, VOSK_MODEL_NAME, load_env, load_settings  # noqa: E402
from stanley.controller import MenuController  # noqa: E402
from stanley.memory.store import MemoryStore  # noqa: E402
from stanley.audio.audio_utils import resample, rms  # noqa: E402
from stanley.audio.stt import WhisperSTT  # noqa: E402
from stanley.audio.tts import PiperTTS  # noqa: E402
from stanley.audio.wakeword import WakeWordDetector  # noqa: E402

try:
    import winsound

    def bip(freq: int = 700, ms: int = 110) -> None:
        try:
            winsound.Beep(freq, ms)
        except Exception:
            pass
except ImportError:
    def bip(freq: int = 700, ms: int = 110) -> None:
        pass


def record(duration_s: float, settings) -> "object | None":
    import numpy as np
    import sounddevice as sd

    rate = settings.audio.sample_rate
    print(f"[..] Enregistrement {duration_s:.1f} s à {rate} Hz — PARLE MAINTENANT")
    bip(880, 120)
    try:
        audio = sd.rec(int(duration_s * rate), samplerate=rate, channels=1, dtype="float32")
        sd.wait()
    except Exception as exc:
        print(f"[!!] Micro indisponible : {exc}")
        return None
    bip(600, 80)
    return np.asarray(audio).reshape(-1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-llm", action="store_true", help="ne teste pas l'appel LLM distant")
    parser.add_argument("--skip-tts", action="store_true", help="ne teste pas la synthèse vocale")
    parser.add_argument("--duree", type=float, default=5.0, help="durée d'enregistrement (s)")
    args = parser.parse_args()

    load_env()
    settings = load_settings()
    failures: list[str] = []

    print("=" * 64)
    print(" VÉRIFICATION VOIX STANLEY — transcription 100 % locale")
    print("=" * 64)

    # ---- 1. Micro ----
    audio_48k = record(args.duree, settings)
    if audio_48k is None:
        return 1
    level = rms(audio_48k)
    print(f"[ok] Micro capté — niveau RMS {level:.4f} (seuil parole {settings.audio.vad_threshold})")
    if level < settings.audio.vad_threshold:
        print("[!!] Niveau très faible : vérifie le micro par défaut ou rapproche-toi.")
        failures.append("micro_niveau_faible")

    # ---- 2. Transcription locale ----
    print("[..] Transcription faster-whisper (premier chargement possible…)")
    stt = WhisperSTT(model_name=settings.audio.stt_model, device=settings.audio.stt_device)
    t0 = time.perf_counter()
    mono16 = resample(audio_48k, settings.audio.sample_rate, settings.audio.stt_rate)
    try:
        result = stt.transcribe(mono16)
    except Exception as exc:
        print(f"[!!] Transcription échouée : {exc}")
        return 1
    print(f"[ok] Transcrit en {result.latency_ms:.0f} ms ({result.device}) : « {result.text or '(rien)'} »")
    if not result.text.strip():
        print("[!!] Aucune parole transcrite — réessaie en parlant plus fort.")
        return 2
    failures.extend([])

    # ---- 3. Wake word (test texte, sans boucle micro) ----
    wake = WakeWordDetector(
        "vosk" if (VOSK_DIR / VOSK_MODEL_NAME / "conf" / "model.conf").exists() else settings.audio.wakeword
    )
    print(f"[ok] Wake word : méthode « {wake.method} » ({wake.error or 'prêt'})")
    wake.close()

    # ---- 4. Assistant ----
    bus = EventBus()
    store = MemoryStore(ROOT / "data" / "verif-voix.db")
    menu = MenuController(bus)
    assistant = Assistant(store, bus, menu)
    question = result.text.strip()
    print(f"[..] Assistant (question : « {question} »)")
    t0 = time.perf_counter()
    reply = asyncio.run(assistant.handle_text(question, source="voice"))
    dt = (time.perf_counter() - t0) * 1000
    print(f"[ok] Réponse ({dt:.0f} ms, source {reply.source}"
          + (f", {reply.provider}" if reply.provider else "") + f") : « {reply.text} »")
    if reply.source == "llm" and reply.action == "llm_error":
        failures.append("llm_indisponible")
    if args.skip_llm:
        print("[--] Test LLM volontairement ignoré.")

    # ---- 5. Synthèse vocale ----
    if not args.skip_tts:
        tts = PiperTTS(voice_name=settings.audio.tts_voice, enabled=settings.audio.tts_enabled)
        if not tts.available:
            print("[!!] Voix Piper introuvable — lance scripts/telecharger_modeles.py piper")
            failures.append("tts_manquant")
        else:
            print("[..] Stanley va parler (Piper local)…")
            t0 = time.perf_counter()
            spoken = tts.speak(reply.text)
            print(f"[ok] Parlé en {spoken:.1f} s — tu as dû entendre la réponse.")
    else:
        print("[--] Synthèse vocale volontairement ignorée.")

    try:
        (ROOT / "data" / "verif-voix.db").unlink(missing_ok=True)
    except Exception:
        pass

    print("=" * 64)
    if failures:
        print(f"RÉSULTAT : problèmes détectés → {', '.join(failures)}")
        return 2
    print("RÉSULTAT : chaîne vocale OK ✔ (micro → transcription → assistant → voix)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
