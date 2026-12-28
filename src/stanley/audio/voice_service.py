"""Service vocal de Stanley : micro permanent, push-to-talk, wake word,
transcription locale puis réponse (LLM + synthèse vocale).

Fil de vie d'une interaction :
  idle → listening (Espace ou « Stanley ») → transcribing (Whisper)
  → thinking (chaîne LLM / action locale) → speaking (Piper) → idle
"""

from __future__ import annotations

import asyncio
from collections import deque
import logging
import re
import threading
import time
from typing import Callable

import numpy as np

from ..config import Settings, env
from ..memory.store import MemoryStore
from .audio_utils import resample, rms
from .stt import PROJECT_VOCABULARY, WhisperSTT
from .tts import PiperTTS
from .wakeword import WakeWordDetector

logger = logging.getLogger("stanley.voice")

STATES = ("off", "idle", "listening", "transcribing", "thinking", "speaking", "error")


def adaptive_vad_threshold(base_threshold: float, noise_floor: float) -> float:
    """Seuil VAD adapté au bruit ambiant mesuré (RMS), sans dépendance externe."""
    base = max(0.0005, float(base_threshold))
    floor = max(0.0, float(noise_floor))
    return max(base, min(0.25, floor * 2.5 + 0.0015))


class VoiceService:
    def __init__(
        self,
        settings_provider: Callable[[], Settings],
        bus,
        store: MemoryStore,
        assistant,  # stanley.brain.assistant.Assistant
        logger: logging.Logger | None = None,
        lexicon=None,  # stanley.audio.lexicon.VoiceLexicon
    ) -> None:
        self._settings_provider = settings_provider
        self._bus = bus
        self._store = store
        self._assistant = assistant
        self._lexicon = lexicon
        self.log = logger or logging.getLogger("stanley.voice")

        audio = settings_provider().audio
        self.state = "off"
        self.mic_error: str | None = None
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stream = None
        self._ptt = False
        self._wake_mode = False
        self._capture: list[np.ndarray] = []
        # Pré-roll : garde le début de la demande prononcée juste avant le réveil.
        self._pre_roll: deque[np.ndarray] = deque(maxlen=15)
        self._capture_started = 0.0
        self._last_voice = 0.0
        self._speech_seen = False
        self._last_transcript = ""
        self._mic_level: float = 0.0  # niveau RMS instantané du micro (0..1)
        self._paused = False
        self._noise_floor: float = 0.0
        self._calibrated_threshold: float = float(audio.vad_threshold)
        self._pending_confirmation: str | None = None
        self._followup_until: float = 0.0
        self._wake_cooldown_until: float = 0.0
        self._speech_interrupted = False
        self._voice_identity = None  # callable optionnel (samples, rate) -> {action: allow|guest|keyboard}

        prompt_provider = (
            (lambda: self._lexicon.build_whisper_prompt(PROJECT_VOCABULARY))
            if self._lexicon is not None
            else None
        )
        self.stt = WhisperSTT(
            model_name=audio.stt_model,
            device=audio.stt_device,
            prompt_provider=prompt_provider,
        )
        self.tts = PiperTTS(
            voice_name=audio.tts_voice,
            output_device=audio.output_device,
            enabled=audio.tts_enabled,
        )
        wake_method = audio.wakeword
        if wake_method == "auto" and not env("PICOVOICE_ACCESS_KEY"):
            wake_method = "vosk" if (self._vosk_available()) else "off"
        self.wake = WakeWordDetector(wake_method, porcupine_access_key=env("PICOVOICE_ACCESS_KEY"))

    @staticmethod
    def _vosk_available() -> bool:
        from ..config import VOSK_DIR, VOSK_MODEL_NAME

        return (VOSK_DIR / VOSK_MODEL_NAME / "conf" / "model.conf").exists()

    # ----------------------------------------------------------------- état
    def _set_state(self, state: str, **extra) -> None:
        self.state = state
        payload = {
            "type": "voice_state",
            "state": state,
            "wake": self.wake.method if self.wake else "off",
            "ptt": self._ptt,
            "paused": self._paused,
            "tts": self.tts.available,
            **extra,
        }
        self._bus.publish(payload)
        self.log.debug("état vocal : %s", state)

    # ------------------------------------------------------------- démarrage
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._run, name="stanley-voice", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.tts.stop()
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._thread = None
        self._set_state("off")

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        loop.create_task(self._startup())
        try:
            loop.run_forever()
        finally:
            self._close_stream()
            self.wake.close() if self.wake else None
            loop.close()
            self._loop = None

    async def _startup(self) -> None:
        import sounddevice as sd

        audio = self._settings_provider().audio
        try:
            self._set_state("starting")
            self._stream = sd.InputStream(
                samplerate=audio.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=int(audio.sample_rate // 10),  # blocs de 100 ms
                device=audio.input_device,
                callback=self._on_audio,
            )
            self._stream.start()
            self.mic_error = None
            self._wake_cooldown_until = time.perf_counter() + 1.5
            self._set_state("idle")
            self.log.info(
                "Micro actif (%d Hz) — Espace = push-to-talk, wake word = %s",
                audio.sample_rate,
                self.wake.method if self.wake else "off",
            )
            if hasattr(self.stt, "load") and not getattr(self.stt, "loaded", False):
                threading.Thread(target=self._preload_stt, name="stanley-stt-preload", daemon=True).start()
        except Exception as exc:  # noqa: BLE001
            self.mic_error = str(exc)
            self.log.error("Micro indisponible : %s", exc)
            self._set_state("error", error=str(exc))

    def _preload_stt(self) -> None:
        try:
            self.stt.load()
        except Exception as exc:  # noqa: BLE001
            self.log.debug("Préchargement Whisper différé : %s", exc)

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None

    # --------------------------------------------------------- capture micro
    def _on_audio(self, indata, frames, time_info, status) -> None:  # noqa: ANN001
        """Copie le bloc puis laisse la boucle asyncio traiter audio et wake word."""
        if status:
            self.log.debug("portaudio : %s", status)
        block = indata[:, 0].copy()
        loop = self._loop
        if loop is None:
            # Compatibilité tests / appels simulés avant le démarrage du service.
            self._process_audio_block(block)
            return
        if loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(self._process_audio_block, block)
        except RuntimeError:
            # La boucle vient de s'arrêter pendant la fermeture du flux.
            return

    def _process_audio_block(self, block: np.ndarray) -> None:
        """VAD, capture et détection du mot de réveil hors du callback PortAudio."""
        audio = self._settings_provider().audio

        with self._lock:
            # Niveau micro en temps réel (barre de son), toujours mesuré
            level = rms(block)
            self._mic_level = level
            if self._paused:
                return

            # Calibration continue du bruit ambiant (plancher RMS lissé).
            if self.state != "listening" or not self._speech_seen:
                if level < max(float(audio.vad_threshold) * 4.0, 0.05):
                    self._noise_floor = (
                        level if self._noise_floor <= 0.0 else self._noise_floor * 0.9 + level * 0.1
                    )
                    self._calibrated_threshold = adaptive_vad_threshold(
                        audio.vad_threshold, self._noise_floor
                    )

            if self.state == "listening":
                self._capture.append(block)
                now = time.perf_counter()
                threshold = adaptive_vad_threshold(audio.vad_threshold, self._noise_floor)
                self._calibrated_threshold = threshold
                if level >= threshold:
                    self._speech_seen = True
                    self._last_voice = now
                # Fin de phrase : silence après avoir parlé (~1,2 s réglable).
                silence_elapsed_ms = (now - self._last_voice) * 1000.0
                if (
                    self._speech_seen
                    and (self._wake_mode or not self._ptt)
                    and silence_elapsed_ms >= audio.silence_ms
                ):
                    self._finish_capture_locked("silence")
                # Mode wake sans parole : abandon après 3,5 s
                elif self._wake_mode and (now - self._capture_started) > 3.5 and not self._speech_seen:
                    self._cancel_capture_locked("aucune parole")
                # Durée max (jusqu'à 60 s configurable)
                elif now - self._capture_started >= audio.max_record_s:
                    self._finish_capture_locked("max")
            elif self.state == "speaking":
                # Barge-in : la voix de l'utilisateur interrompt la parole TTS.
                exp = self._settings_provider().experience
                threshold = adaptive_vad_threshold(audio.vad_threshold, self._noise_floor)
                if exp.barge_in_enabled and level >= max(threshold * 2.5, 0.025):
                    self._speech_interrupted = True
                    self.tts.stop()
                    self._begin_capture_locked(wake=True)
                    self._wake_mode = True
                    self._set_state("listening", barge_in=True)
            elif self.state == "idle":
                exp = self._settings_provider().experience
                now = time.perf_counter()
                self._pre_roll.append(block)
                threshold = adaptive_vad_threshold(audio.vad_threshold, self._noise_floor)
                if (
                    exp.followup_window_s > 0
                    and self._followup_until > now
                    and now >= self._wake_cooldown_until
                    and level >= max(threshold * 2.2, 0.018)
                ):
                    # Conversation de suivi : pas besoin de répéter « Stanley ».
                    self._followup_until = 0.0
                    self._begin_capture_locked(wake=True, pre_roll=True)
                    self._set_state("listening", followup=True)
                    return
                # Wake word filtré par cooldown + grammaire stricte [unk] (garde le silence pour finaliser Vosk).
                if (
                    self.wake is not None
                    and self.wake.enabled
                    and now >= self._wake_cooldown_until
                ):
                    mono16 = resample(block, audio.sample_rate, audio.stt_rate)
                    if self.wake.feed(mono16):
                        self.log.info("Wake word détecté — écoute")
                        self._begin_capture_locked(wake=True, pre_roll=True)

    # --------------------------------------------------------- commande PTT
    def ptt_down(self) -> None:
        with self._lock:
            if self._paused:
                return
            if self.state == "speaking":
                self.tts.stop()  # interruption : on réécoute
            if self.state not in ("idle", "speaking"):
                return
            self._ptt = True
            self._begin_capture_locked(wake=False)

    def ptt_up(self) -> None:
        with self._lock:
            self._ptt = False
            if self.state != "listening":
                return
            if self._speech_seen:
                self._finish_capture_locked("ptt_release")
            else:
                # Relâché trop vite : on continue d'écouter un peu (mode wake)
                self._wake_mode = True
                self._capture_started = time.perf_counter()

    # ----------------------------------------------------------- transitions
    def _begin_capture_locked(self, *, wake: bool, pre_roll: bool = False) -> None:
        if pre_roll and self._pre_roll:
            self._capture = list(self._pre_roll)
            self._speech_seen = True
            self._last_voice = time.perf_counter()
        else:
            self._capture = []
            self._speech_seen = False
            self._last_voice = 0.0
        self._pre_roll.clear()
        self._wake_mode = wake
        self._capture_started = time.perf_counter()
        self._set_state("listening")
        if wake:
            if self.wake is not None:
                self.wake.reset()
            self._play_ack()

    def _finish_capture_locked(self, reason: str) -> None:
        audio = self._capture
        had_speech = bool(self._speech_seen)
        rate = self._settings_provider().audio.sample_rate
        self._capture = []
        self._speech_seen = False
        self._wake_cooldown_until = time.perf_counter() + 1.2
        self._set_state("transcribing", reason=reason)
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(
                lambda: loop.create_task(self._process_audio(audio, rate, had_speech=had_speech))
            )

    def _cancel_capture_locked(self, reason: str) -> None:
        self._capture = []
        self._pre_roll.clear()
        self._speech_seen = False
        self._wake_cooldown_until = time.perf_counter() + 1.2
        self._set_state("idle", note=reason)
        if self.wake is not None:
            self.wake.reset()

    # ------------------------------------------------------- pipeline parole
    @staticmethod
    def _confirmation_kind(text: str) -> str:
        norm = text.lower().strip()
        if re.match(r"^(oui|ouais|d'accord|ok|confirme|vas[- ]y|exact|correct)\b", norm):
            return "yes"
        if re.match(r"^(non|niet|annule|pas\s+maintenant|stop|faux)\b", norm):
            return "no"
        return "other"

    async def _process_audio(
        self, chunks: list[np.ndarray], rate: int, *, had_speech: bool = True
    ) -> None:
        try:
            if not chunks:
                self._set_state("idle")
                return
            raw = np.concatenate(chunks)
            stt_rate = float(self._settings_provider().audio.stt_rate)
            mono16 = resample(raw, rate, int(stt_rate))
            # Vrai contenu parlé ? (évite de lancer Whisper sur du silence)
            if not had_speech or mono16.size < 1600:
                self._set_state("idle", note="trop court")
                return
            result = await asyncio.to_thread(self.stt.transcribe, mono16)
            raw_text = result.text.strip()
            corrections: list[dict[str, str]] = []
            text = raw_text
            if self._lexicon is not None and raw_text:
                text, corrections = self._lexicon.apply_corrections(raw_text)
                self._lexicon.record_transcript(raw_text, text, float(getattr(result, "confidence", 1.0)))
            self._last_transcript = text
            payload = {
                "type": "assistant_transcript",
                "text": text,
                "latency_ms": round(result.latency_ms, 1),
                "model": result.model,
                "device": result.device,
                "language": getattr(result, "language", "fr"),
                "confidence": round(float(getattr(result, "confidence", 1.0)), 3),
                "uncertain": bool(getattr(result, "uncertain", False)),
                "input_rate": rate,
                "stt_rate": int(stt_rate),
                "resampled": int(rate) != int(stt_rate),
            }
            if corrections:
                payload["raw_text"] = raw_text
                payload["corrections"] = corrections
            self._bus.publish(payload)
            if not text:
                self._set_state("idle", note="rien compris")
                return

            # Confirmation vocale en cas de doute sur la transcription.
            if self._pending_confirmation is not None:
                kind = self._confirmation_kind(text)
                if kind == "yes":
                    text = self._pending_confirmation
                    self._pending_confirmation = None
                elif kind == "no":
                    self._pending_confirmation = None
                    self._last_transcript = ""
                    self._bus.publish(
                        {
                            "type": "assistant_reply",
                            "text": "Très bien, je n'ai rien fait.",
                            "source": "voice",
                            "action": "transcript_cancelled",
                        }
                    )
                    self._set_state("idle", note="transcription annulée")
                    return
                else:
                    self._pending_confirmation = None
            elif bool(getattr(result, "uncertain", False)):
                self._pending_confirmation = text
                prompt = f"J'ai entendu « {text} ». Est-ce bien ça ?"
                self._bus.publish(
                    {
                        "type": "assistant_reply",
                        "text": prompt,
                        "source": "voice",
                        "action": "confirm_transcript",
                        "data": {"transcript": text, "confidence": round(float(getattr(result, "confidence", 0.0)), 3)},
                    }
                )
                self._set_state("idle", note="confirmation demandée")
                if self.tts.available and self._settings_provider().audio.voice_answers:
                    await self.speak_reply(prompt)
                return

            # Reconnaissance de voix de confort (si activée et consentie).
            if self._voice_identity is not None:
                try:
                    identity = self._voice_identity(mono16, int(stt_rate))
                except Exception as exc:  # noqa: BLE001
                    self.log.info("Reconnaissance vocale ignorée : %s", exc)
                    identity = {"action": "allow"}
                action = str((identity or {}).get("action", "allow"))
                if action in ("guest", "keyboard"):
                    self._bus.publish(
                        {
                            "type": "assistant_reply",
                            "text": (
                                "Voix inconnue : mode invité, seules les commandes simples sont disponibles."
                                if action == "guest"
                                else "Voix inconnue : utilise le clavier ou demande à Dylan d'enregistrer sa voix."
                            ),
                            "source": "voice",
                            "action": f"voice_id_{action}",
                        }
                    )
                    if action == "guest":
                        self._followup_until = time.perf_counter()
                    else:
                        self._followup_until = 0.0
                    self._set_state("idle", note="voix_inconnue")
                    return

            self._set_state("thinking")
            reply = await self._assistant.handle_text(text, source="voice")
            self._set_state("idle")
            if self.tts.available and self._settings_provider().audio.voice_answers and reply.text:
                await self.speak_reply(reply.text)
            exp = self._settings_provider().experience
            if exp.followup_window_s > 0:
                self._followup_until = time.perf_counter() + float(exp.followup_window_s)
                self._set_state("idle", followup=True)
        except Exception as exc:  # noqa: BLE001
            self.log.error("Pipeline vocal échoué : %s", exc, exc_info=True)
            self._set_state("error", error=str(exc))
            self._set_state("idle")

    # ------------------------------------------------------------- parole TTS
    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        import re as _re

        clean = " ".join((text or "").split())
        if not clean:
            return []
        parts = [p.strip() for p in _re.split(r"(?<=[.!?…])\s+", clean) if p.strip()]
        return parts or [clean]

    def _publish_voice_level(self, level: float) -> None:
        """Publie l'enveloppe vocale TTS réelle (0..1) pour l'hologramme."""
        try:
            value = max(0.0, min(1.0, float(level)))
        except (TypeError, ValueError):
            value = 0.0
        self._bus.publish({"type": "voice_level", "level": round(value, 3), "state": "speaking"})

    async def speak_reply(self, text: str) -> None:
        if not self.tts.available:
            return
        self._speech_interrupted = False
        self._set_state("speaking")
        loop = asyncio.get_running_loop()
        exp = self._settings_provider().experience
        sentences = self._split_sentences(text) if exp.voice_progressive else [text]
        last_level_at = 0.0

        def on_level(level: float) -> None:
            nonlocal last_level_at
            now = time.perf_counter()
            if level > 0.0 and now - last_level_at < 0.035:
                return
            last_level_at = now
            try:
                loop.call_soon_threadsafe(self._publish_voice_level, level)
            except RuntimeError:
                pass

        try:
            for idx, sentence in enumerate(sentences):
                if self._speech_interrupted:
                    break
                self._bus.publish(
                    {
                        "type": "assistant_speech_sentence",
                        "index": idx,
                        "total": len(sentences),
                        "text": sentence,
                    }
                )
                await loop.run_in_executor(
                    None,
                    self.tts.speak,
                    sentence,
                    lambda: self._speech_interrupted,
                    on_level,
                )
        finally:
            self._publish_voice_level(0.0)
            self._wake_cooldown_until = time.perf_counter() + 1.2
            if self.wake is not None:
                self.wake.reset()
            if self.state == "speaking":
                self._set_state("idle")

    def stop_speaking(self) -> None:
        self._speech_interrupted = True
        self.tts.stop()

    def pause_listening(self, reason: str = "user") -> dict:
        """Interrompt l'écoute (PTT/wake) sans éteindre le micro ni la voix."""
        with self._lock:
            self._paused = True
            self._ptt = False
            if self.state == "listening":
                self._capture = []
                self._pre_roll.clear()
            self.tts.stop()
            self._set_state("idle", reason=reason, paused=True)
        return {"ok": True, "paused": True, "state": self.state}

    def resume_listening(self) -> dict:
        with self._lock:
            self._paused = False
            if self.state in ("idle", "off"):
                self._set_state("idle", paused=False)
            else:
                self._set_state(self.state, paused=False)
        return {"ok": True, "paused": False, "state": self.state}

    # ----------------------------------------------------------------- ack
    def _play_ack(self) -> None:
        """Petit « bip » de reconnaissance du wake word."""
        try:
            import sounddevice as sd

            sr = 22050
            t = np.linspace(0, 0.09, int(sr * 0.09), endpoint=False)
            beep = (np.sin(2 * np.pi * 880 * t) * 0.18).astype(np.float32)
            sd.play(beep, samplerate=sr, device=self.tts.output_device)
        except Exception:  # noqa: BLE001
            pass

    # -------------------------------------------------------------- statut
    def get_status(self) -> dict:
        import sounddevice as sd

        audio = self._settings_provider().audio
        out_dev = audio.output_device
        out_name = "défaut (système)"
        try:
            devs = sd.query_devices()
            if out_dev is not None and 0 <= out_dev < len(devs):
                out_name = str(devs[out_dev]["name"])
        except Exception:  # noqa: BLE001
            pass
        with self._lock:
            mic_level = self._mic_level
        return {
            "state": self.state,
            "error": self.mic_error,
            "wake": self.wake.method if self.wake else "off",
            "stt_model": audio.stt_model,
            "stt_device": self.stt.active_device if self.stt.loaded else "non chargé",
            "tts_voice": audio.tts_voice,
            "tts_available": self.tts.available,
            "sample_rate": audio.sample_rate,
            "input_rate": audio.sample_rate,
            "stt_rate": audio.stt_rate,
            "resampling": audio.sample_rate != audio.stt_rate,
            "input_device": audio.input_device,
            "vad_threshold": audio.vad_threshold,
            "calibrated_vad_threshold": round(self._calibrated_threshold, 5),
            "noise_floor": round(self._noise_floor, 5),
            "silence_ms": audio.silence_ms,
            "max_record_s": audio.max_record_s,
            "paused": self._paused,
            "transcript": self._last_transcript,
            "pending_confirmation": self._pending_confirmation,
            "mic_level": round(mic_level, 4),
            "output_device": out_dev,
            "output_device_name": out_name,
        }
