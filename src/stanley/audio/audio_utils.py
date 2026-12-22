"""Utilitaires audio : rééchantillonnage, niveau RMS, conversions PCM."""

from __future__ import annotations

import io
import math
import wave

import numpy as np
from scipy.signal import resample_poly


def to_mono(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr.reshape(-1)


def rms(samples: np.ndarray) -> float:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


def resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Rééchantillonne un signal mono flottant (filtre anti-repliement polyphase)."""
    mono = to_mono(samples)
    if src_rate == dst_rate or mono.size == 0:
        return mono.astype(np.float32, copy=False)
    g = math.gcd(int(src_rate), int(dst_rate))
    up = int(dst_rate // g)
    down = int(src_rate // g)
    out = resample_poly(mono, up, down)
    return np.asarray(out, dtype=np.float32)


def float_to_pcm16(samples: np.ndarray) -> bytes:
    mono = to_mono(samples)
    clipped = np.clip(mono, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    """Encode un signal flottant mono en WAV PCM 16 bits (pour API distante éventuelle)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(rate))
        wf.writeframes(float_to_pcm16(samples))
    return buf.getvalue()
