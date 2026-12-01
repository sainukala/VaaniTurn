"""Small audio helpers shared by the simulator and the eval scripts.

Everything inside VaaniTurn works on mono float32 arrays in [-1, 1].
"""

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

EPS = 1e-12


def load(path: str | Path, sr: int | None = None) -> tuple[np.ndarray, int]:
    """Load an audio file as mono float32, optionally resampled to `sr`."""
    x, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr is not None and sr != file_sr:
        x = resample(x, file_sr, sr)
        file_sr = sr
    return x.astype(np.float32), file_sr


def save(path: str | Path, x: np.ndarray, sr: int) -> None:
    """Save as 16-bit PCM WAV (what phone systems and STT APIs expect)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")


def resample(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return x.astype(np.float32)
    g = gcd(sr_in, sr_out)
    return resample_poly(x, sr_out // g, sr_in // g).astype(np.float32)


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.round(np.clip(x, -1.0, 32767 / 32768) * 32768).astype(np.int16)


def from_int16(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.float32) / 32768.0).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)) + EPS))


def db(power_ratio: float) -> float:
    return float(10 * np.log10(power_ratio + EPS))


def active_level(x: np.ndarray, sr: int, frame_ms: float = 20.0, floor_db: float = -50.0) -> float:
    """Power of the speech-active part of a signal (simplified ITU-T P.56 idea).

    Silence between words should not count when we say "mix noise at 10 dB SNR":
    a clip that is half silence would otherwise get noise 3 dB too quiet.
    Frames more than 40 dB below the loudest frame, or below `floor_db` dBFS,
    are treated as silence.
    """
    n = max(1, int(sr * frame_ms / 1000))
    usable = len(x) // n * n
    if usable == 0:
        return float(np.mean(np.square(x, dtype=np.float64)) + EPS)
    frames = x[:usable].reshape(-1, n).astype(np.float64)
    power = np.mean(frames**2, axis=1) + EPS
    power_db = 10 * np.log10(power)
    keep = (power_db > power_db.max() - 40.0) & (power_db > floor_db)
    if not keep.any():
        return float(power.mean())
    return float(power[keep].mean())


def snr_db(clean: np.ndarray, noise: np.ndarray, sr: int) -> float:
    """SNR using the speech-active level of `clean` and the mean power of `noise`."""
    return db(active_level(clean, sr) / (np.mean(np.square(noise, dtype=np.float64)) + EPS))


def align(reference: np.ndarray, processed: np.ndarray, max_shift: int) -> tuple[np.ndarray, int]:
    """Undo a codec's fixed delay so output lines up sample-for-sample with input.

    Returns the processed signal shifted and trimmed/padded to len(reference),
    and the detected delay in samples (positive = processed lags reference).
    """
    n = min(len(reference), len(processed))
    if n == 0:
        return np.zeros_like(reference), 0
    ref = reference[:n].astype(np.float64)
    proc = processed[:n].astype(np.float64)
    corr = np.correlate(proc, ref, mode="full") if n <= 4096 else _fft_xcorr(proc, ref)
    lags = np.arange(-n + 1, n)
    window = np.abs(lags) <= max_shift
    delay = int(lags[window][np.argmax(corr[window])])
    out = processed[delay:] if delay >= 0 else np.concatenate([np.zeros(-delay, processed.dtype), processed])
    out = out[: len(reference)]
    if len(out) < len(reference):
        out = np.concatenate([out, np.zeros(len(reference) - len(out), out.dtype)])
    return out.astype(np.float32), delay


def _fft_xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = len(a) + len(b) - 1
    size = 1 << (n - 1).bit_length()
    fa = np.fft.rfft(a, size)
    fb = np.fft.rfft(b, size)
    c = np.fft.irfft(fa * np.conj(fb), size)
    # reorder to match np.correlate(a, b, "full") lag order: -(len(b)-1) .. len(a)-1
    return np.concatenate([c[-(len(b) - 1):], c[: len(a)]]) if len(b) > 1 else c[: len(a)]
