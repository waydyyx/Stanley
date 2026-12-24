"""Service vocal de Stanley : micro permanent, push-to-talk, wake word,
transcription locale puis réponse (LLM + synthèse vocale).

Fil de vie d'une interaction :
  idle → listening (Espace ou « Stanley ») → transcribing (Whisper)
  → thinking (chaîne LLM / action locale) → speaking (Piper) → idle
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from typing import Callable

import numpy as np

from ..config import Settings, env
from ..memory.store import MemoryStore
from .audio_utils import resample, rms
from .stt import WhisperSTT
from .tts import PiperTTS
from .wakeword import WakeWordDetector

logger = logging.getLogger("stanley.voice")

STATES = ("off", "idle", "listening", "transcribing", "thinking", "speaking", "error")


class VoiceService:
    def __init__(
        self,
        settings_provider: Callable[[], Settings],
        bus,
        store: MemoryStore,
        assistant,  # stanley.brain.assistant.Assistant
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings_provider = settings_provider
        self._bus = bus
        self._store = store
        self._assistant = assistant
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
        self._capture_started = 0.0
        self._last_voice = 0.0
        self._speech_seen = False
        self._last_transcript = ""
        self._mic_level: float = 0.0  # niveau RMS instantané du micro (0..1)
        self._paused = False

        self.stt = WhisperSTT(model_name=audio.stt_model, device=audio.stt_device)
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
            self._set_state("idle")
            self.log.info(
                "Micro actif (%d Hz) — Espace = push-to-talk, wake word = %s",
                audio.sample_rate,
                self.wake.method if self.wake else "off",
            )
        except Exception as exc:  # noqa: BLE001
            self.mic_error = str(exc)
            self.log.error("Micro indisponible : %s", exc)
            self._set_state("error", error=str(exc))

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
        """Callback PortAudio : très léger, délègue le lourd au fil principal."""
        if status:
            self.log.debug("portaudio : %s", status)
        block = indata[:, 0].copy()
        audio = self._settings_provider().audio

        with self._lock:
            # Niveau micro en temps réel (barre de son), toujours mesuré
            self._mic_level = rms(block)
            if self._paused:
                return

            if self.state == "listening":
                self._capture.append(block)
                level = rms(block)
                now = time.perf_counter()
                if level >= audio.vad_threshold:
                    self._speech_seen = True
                    self._last_voice = now
                # Fin auto (mode wake) : silence après avoir parlé
                if (
                    self._wake_mode
                    and self._speech_seen
                    and (now - self._last_voice) * 1000.0 >= audio.silence_ms
                ):
                    self._finish_capture_locked("silence")
                # Mode wake sans parole : abandon après 3,5 s
                elif self._wake_mode and (now - self._capture_started) > 3.5 and not self._speech_seen:
                    self._cancel_capture_locked("aucune parole")
                # Durée max
                elif now - self._capture_started >= audio.max_record_s:
                    self._finish_capture_locked("max")
            elif self.state == "idle" and self.wake is not None and self.wake.enabled:
                mono16 = resample(block, audio.sample_rate, audio.stt_rate)
                if self.wake.feed(mono16):
                    self.log.info("Wake word détecté — écoute")
                    self._begin_capture_locked(wake=True)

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
    def _begin_capture_locked(self, *, wake: bool) -> None:
        self._capture = []
        self._wake_mode = wake
        self._speech_seen = False
        self._capture_started = time.perf_counter()
        self._last_voice = 0.0
        self._set_state("listening")
        if wake:
            self._play_ack()

    def _finish_capture_locked(self, reason: str) -> None:
        audio = self._capture
        rate = self._settings_provider().audio.sample_rate
        self._capture = []
        self._set_state("transcribing", reason=reason)
        loop = self._loop
        if loop is not None:
            loop.call_soon_threadsafe(lambda: loop.create_task(self._process_audio(audio, rate)))

    def _cancel_capture_locked(self, reason: str) -> None:
        self._capture = []
        self._speech_seen = False
        self._set_state("idle", note=reason)
        if self.wake is not None:
            self.wake.reset()

    # ------------------------------------------------------- pipeline parole
    async def _process_audio(self, chunks: list[np.ndarray], rate: int) -> None:
        try:
            if not chunks:
                self._set_state("idle")
                return
            raw = np.concatenate(chunks)
            mono16 = resample(raw, rate, self._settings_provider().audio.stt_rate)
            # Vrai contenu parlé ? (évite de lancer Whisper sur du silence)
            if not self._speech_seen or mono16.size < 1600:
                self._set_state("idle", note="trop court")
                return
            result = await asyncio.to_thread(self.stt.transcribe, mono16)
            text = result.text.strip()
            self._last_transcript = text
            self._bus.publish(
                {
                    "type": "assistant_transcript",
                    "text": text,
                    "latency_ms": round(result.latency_ms, 1),
                    "model": result.model,
                    "device": result.device,
                }
            )
            if not text:
                self._set_state("idle", note="rien compris")
                return
            self._set_state("thinking")
            reply = await self._assistant.handle_text(text, source="voice")
            self._set_state("idle")
            if self.tts.available and self._settings_provider().audio.voice_answers and reply.text:
                await self.speak_reply(reply.text)
        except Exception as exc:  # noqa: BLE001
            self.log.error("Pipeline vocal échoué : %s", exc, exc_info=True)
            self._set_state("error", error=str(exc))
            self._set_state("idle")

    # ------------------------------------------------------------- parole TTS
    async def speak_reply(self, text: str) -> None:
        if not self.tts.available:
            return
        self._set_state("speaking")
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(None, self.tts.speak, text)
        finally:
            if self.state == "speaking":
                self._set_state("idle")

    def stop_speaking(self) -> None:
        self.tts.stop()

    def pause_listening(self, reason: str = "user") -> dict:
        """Interrompt l'écoute (PTT/wake) sans éteindre le micro ni la voix."""
        with self._lock:
            self._paused = True
            self._ptt = False
            if self.state == "listening":
                self._capture = []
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
            "paused": self._paused,
            "transcript": self._last_transcript,
            "mic_level": round(mic_level, 4),
            "output_device": out_dev,
            "output_device_name": out_name,
        }
