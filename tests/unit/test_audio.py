"""Tests des utilitaires audio et de la détection du mot de réveil (texte)."""

from __future__ import annotations

import numpy as np

from stanley.audio.audio_utils import float_to_pcm16, resample, rms, wav_bytes
from stanley.audio.tts import split_sentences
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
    assert not text_contains_wake("bonjour")
    assert not text_contains_wake("stanislav")


def test_wake_detector_off():
    from stanley.audio.wakeword import WakeWordDetector

    det = WakeWordDetector("off")
    assert not det.enabled
    assert not det.feed(np.zeros(1600, dtype=np.float32))
    det.close()
