"""Tests des utilitaires audio et de la détection du mot de réveil (texte)."""

from __future__ import annotations

import numpy as np

from stanley.audio.audio_utils import float_to_pcm16, resample, rms, wav_bytes
from stanley.audio.tts import audio_envelope, split_sentences
from stanley.audio.wakeword import text_contains_wake


def test_resample_48k_vers_16k():
    # sinusoïde 440 Hz à 48 kHz → doit rester une sinusoïde à 16 kHz
    t = np.arange(4800) / 48000.0
    sig = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    out = resample(sig, 48000, 16000)
    assert out.size == 1600
    # corrélation avec la sinusoïde attendue
    expected = np.sin(2 * np.pi * 440 * np.arange(1600) / 16000.0)
    corr = float(np.dot(out, expected)) / (np.linalg.norm(out) * np.linalg.norm(expected))
    assert corr > 0.99


def test_resample_noop_si_meme_rate():
    sig = np.ones(100, dtype=np.float32)
    out = resample(sig, 16000, 16000)
    assert out.size == 100


def test_resample_stereo_vers_mono():
    sig = np.zeros((100, 2), dtype=np.float32)
    sig[:, 0] = 1.0
    out = resample(sig, 48000, 16000)
    assert out.ndim == 1
    # les bords du filtre présentent des transitoires : on vérifie le cœur du signal
    assert np.allclose(out[5:-5], 0.5, atol=0.01)


def test_rms():
    assert rms(np.zeros(100, dtype=np.float32)) == 0.0
    sig = np.full(100, 0.5, dtype=np.float32)
    assert abs(rms(sig) - 0.5) < 1e-6


def test_float_to_pcm16():
    out = float_to_pcm16(np.array([0.0, 0.5, -0.5], dtype=np.float32))
    assert out == (np.array([0, 16383, -16383], dtype="<i2")).tobytes()


def test_wav_bytes():
    data = wav_bytes(np.zeros(1600, dtype=np.float32), 16000)
    assert data[:4] == b"RIFF"
    assert len(data) > 44


def test_split_sentences():
    text = "Première phrase. Deuxième phrase ! Et une troisième ?"
    parts = split_sentences(text)
    assert parts == ["Première phrase.", "Deuxième phrase !", "Et une troisième ?"]


def test_split_sentences_long_texte():
    long = "mot " * 200
    parts = split_sentences(long.strip())
    assert all(len(p) <= 280 for p in parts)
    assert len(parts) >= 2


def test_split_sentences_markdown_nettoye():
    assert split_sentences("**Salut** _toi_") == ["Salut toi"]


def test_wake_word_variants():
    assert text_contains_wake("stanley")
    assert text_contains_wake("Stanley, quelle heure est-il ?")
    assert text_contains_wake("salut stanly")
    assert text_contains_wake("stanley's")
    assert text_contains_wake("standley")
    assert text_contains_wake("stangley")
    assert text_contains_wake("stan ley")
    assert text_contains_wake("stan")
    assert text_contains_wake("STANLÉ")
    assert not text_contains_wake("bonjour")
    assert not text_contains_wake("stanislav")
    assert not text_contains_wake("standard")


def test_wake_vosk_partial_then_final_reraises_after_reset(monkeypatch):
    from stanley.audio.wakeword import WakeWordDetector

    det = WakeWordDetector("off")
    det.method = "vosk"

    class _Rec:
        def __init__(self):
            self.n = 0

        def AcceptWaveform(self, pcm):
            self.n += 1
            return False

        def PartialResult(self):
            return json.dumps({"partial": "salut stan ley" if self.n < 2 else "salut"})

    import json

    det._vosk_recognizer = _Rec()
    monkeypatch.setattr(det, "reset", lambda: None)
    assert det.feed(np.zeros(1600, dtype=np.float32)) is True
    det._vosk_recognizer = _Rec()
    det._vosk_recognizer.n = 1
    assert det.feed(np.zeros(1600, dtype=np.float32)) is False


def test_wake_detector_off():
    from stanley.audio.wakeword import WakeWordDetector

    det = WakeWordDetector("off")
    assert not det.enabled
    assert not det.feed(np.zeros(1600, dtype=np.float32))
    det.close()


def test_audio_envelope_tts_normalisee():
    rate = 22050
    hop = int(rate * 0.02)
    audio = np.concatenate(
        [
            np.zeros(hop, dtype=np.float32),
            np.full(hop, 0.5, dtype=np.float32),
            np.full(hop, 0.25, dtype=np.float32),
        ]
    )
    env = audio_envelope(audio, rate, frame_s=0.02)
    assert len(env) == 3
    assert env[0] == 0.0
    assert env[1] == 1.0
    assert 0.45 < env[2] < 0.55
    assert all(0.0 <= v <= 1.0 for v in env)
    assert audio_envelope(np.zeros(0, dtype=np.float32), rate) == []
    assert audio_envelope(np.zeros(64, dtype=np.float32), rate) == [0.0]


def test_wake_strict_mode_and_unk_and_tts_lock():
    from stanley.audio.tts import PiperTTS
    from stanley.audio.wakeword import _VOSK_WAKE_GRAMMAR

    assert "[unk]" in _VOSK_WAKE_GRAMMAR
    assert text_contains_wake("stan", allow_partial=False) is False
    assert text_contains_wake("stanley", allow_partial=False) is True
    assert text_contains_wake("salut stan ley", allow_partial=False) is True
    assert hasattr(PiperTTS(), "_speak_lock")
