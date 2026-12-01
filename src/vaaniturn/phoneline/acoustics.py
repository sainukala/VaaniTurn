"""What happens around the caller's phone: background noise and speakerphone echo.

Synthetic noises here are placeholders that need no downloads. For published
results, use real recordings (a folder of WAVs passed as `noise.files`), for
example street, market and TV noise recorded in India, or the open MUSAN and
DEMAND corpora.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfilt

from ..audio import EPS, active_level, load

NOISE_TYPES = ["white", "pink", "brown", "babble", "street", "fan", "file"]


# ---------------------------------------------------------------- noise ----

def _colored(n: int, exponent: float, rng: np.random.Generator) -> np.ndarray:
    """Noise with a 1/f^exponent power spectrum (0 white, 1 pink, 2 brown)."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n)
    f[0] = f[1] if n > 1 else 1.0
    spectrum /= f ** (exponent / 2)
    return np.fft.irfft(spectrum, n)


def _speech_shaped(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Noise with roughly the long-term spectrum of speech (peak near 500 Hz)."""
    sos = butter(2, [150, min(3500, 0.45 * sr)], btype="bandpass", fs=sr, output="sos")
    x = sosfilt(sos, _colored(n, 1.0, rng))
    return x


def _babble(n: int, sr: int, rng: np.random.Generator, talkers: int = 6) -> np.ndarray:
    """Synthetic crowd: several speech-shaped streams with syllable-rate (~4 Hz)
    loudness modulation. A stand-in for a TV in the background or a busy shop."""
    t = np.arange(n) / sr
    out = np.zeros(n)
    for _ in range(talkers):
        rate = rng.uniform(3.0, 5.5)
        env = 0.5 * (1 + np.sin(2 * np.pi * rate * t + rng.uniform(0, 2 * np.pi)))
        env *= 0.5 * (1 + np.sin(2 * np.pi * rng.uniform(0.2, 0.6) * t + rng.uniform(0, 2 * np.pi)))
        out += _speech_shaped(n, sr, rng) * env
    return out


def _horn(sr: int, rng: np.random.Generator) -> np.ndarray:
    """One vehicle horn: a buzzy harmonic tone of 0.2 to 0.9 s."""
    dur = rng.uniform(0.2, 0.9)
    t = np.arange(int(dur * sr)) / sr
    f0 = rng.uniform(350, 520)
    tone = sum(np.sign(np.sin(2 * np.pi * f0 * k * t)) / k for k in (1, 2, 3))
    env = np.minimum(1, np.minimum(t / 0.02, (dur - t) / 0.03))
    return tone * env


def _street(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Traffic rumble (brown noise) plus horn honks at random times, about one
    every 3 seconds: the Indian-road background that breaks many VADs."""
    base = _colored(n, 2.0, rng)
    base /= np.std(base) + EPS
    horns = np.zeros(n)
    t = rng.exponential(3.0)
    while t * sr < n:
        h = _horn(sr, rng)
        i = int(t * sr)
        seg = h[: n - i]
        horns[i:i + len(seg)] += seg * rng.uniform(0.5, 2.0)
        t += rng.exponential(3.0)
    return base + 0.6 * horns


def _fan(n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Ceiling fan or cooler: steady low hum with a slow wobble."""
    t = np.arange(n) / sr
    hum = np.sin(2 * np.pi * 100 * t) + 0.5 * np.sin(2 * np.pi * 200 * t)
    wobble = 1 + 0.2 * np.sin(2 * np.pi * rng.uniform(0.5, 2) * t)
    return 0.3 * hum * wobble + _colored(n, 1.5, rng)


def make_noise(kind: str, n: int, sr: int, rng: np.random.Generator,
               files: list[str | Path] | None = None) -> np.ndarray:
    if kind == "white":
        x = rng.standard_normal(n)
    elif kind == "pink":
        x = _colored(n, 1.0, rng)
    elif kind == "brown":
        x = _colored(n, 2.0, rng)
    elif kind == "babble":
        x = _babble(n, sr, rng)
    elif kind == "street":
        x = _street(n, sr, rng)
    elif kind == "fan":
        x = _fan(n, sr, rng)
    elif kind == "file":
        if not files:
            raise ValueError("noise type 'file' needs noise.files (a list of WAV paths or a folder)")
        x = _noise_from_files(files, n, sr, rng)
    else:
        raise ValueError(f"unknown noise type '{kind}', choose from {NOISE_TYPES}")
    return x.astype(np.float32)


def _noise_from_files(files: list[str | Path], n: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    paths: list[Path] = []
    for f in files:
        p = Path(f)
        paths += sorted(p.rglob("*.wav")) if p.is_dir() else [p]
    if not paths:
        raise FileNotFoundError(f"no noise WAVs found in {files}")
    noise, _ = load(paths[rng.integers(len(paths))], sr)
    if len(noise) < n:
        noise = np.tile(noise, int(np.ceil(n / max(len(noise), 1))))
    start = rng.integers(0, len(noise) - n + 1)
    return noise[start:start + n]


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Scale `noise` so speech-active level / noise level = `snr_db`. Returns (mix, scaled noise)."""
    target = active_level(speech, sr) / (10 ** (snr_db / 10))
    scaled = noise * np.sqrt(target / (np.mean(np.square(noise, dtype=np.float64)) + EPS))
    return (speech + scaled).astype(np.float32), scaled.astype(np.float32)


# ----------------------------------------------------------------- echo ----

def room_impulse_response(sr: int, rt60_s: float, rng: np.random.Generator, length_s: float | None = None,
                          drr_db: float = 3.0) -> np.ndarray:
    """Synthetic room: direct path plus exponentially decaying diffuse tail.
    RT60 of 0.2 to 0.3 s is a furnished bedroom; 0.5 to 0.8 s an echoey hall.
    `drr_db` is the direct-to-reverberant energy ratio; a phone held at arm's
    length on speaker is roughly 0 to 6 dB."""
    length_s = length_s or min(1.0, 1.2 * rt60_s)
    n = max(1, int(length_s * sr))
    t = np.arange(n) / sr
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / max(rt60_s, 1e-3))
    tail[: int(0.002 * sr)] = 0.0
    # walls absorb high frequencies more than low ones
    tail = lfilter([0.6], [1, -0.4], tail)
    tail *= np.sqrt(10 ** (-drr_db / 10) / (np.sum(tail**2) + EPS))
    rir = tail
    rir[0] = 1.0
    return (rir / (np.sqrt(np.sum(rir**2)) + EPS)).astype(np.float32)


def speakerphone_echo(far_end: np.ndarray, n: int, sr: int, delay_ms: float, rt60_s: float,
                      rng: np.random.Generator, overdrive: float = 0.0) -> np.ndarray:
    """The bot's own voice, played out of the caller's loudspeaker and picked up
    again by their microphone. `overdrive` > 0 adds the distortion of a small
    phone speaker pushed to full volume, which phone echo cancellers handle badly."""
    if far_end.size == 0:
        return np.zeros(n, np.float32)
    x = far_end[:n]
    if overdrive > 0:
        x = np.tanh((1 + 10 * overdrive) * x) / np.tanh(1 + 10 * overdrive)
    wet = fftconvolve(x, room_impulse_response(sr, rt60_s, rng))
    d = int(delay_ms * sr / 1000)
    out = np.zeros(n, np.float32)
    seg = wet[: max(0, n - d)]
    out[d:d + len(seg)] = seg
    return out


def mix_at_ser(speech: np.ndarray, echo: np.ndarray, ser_db: float, sr: int) -> np.ndarray:
    """Scale echo so speech-active level / echo-active level = `ser_db` (signal-to-echo ratio)."""
    if not np.any(echo):
        return speech
    gain = np.sqrt(active_level(speech, sr) / (10 ** (ser_db / 10)) / (active_level(echo, sr) + EPS))
    return (speech + gain * echo).astype(np.float32)
