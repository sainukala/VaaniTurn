"""What the network does to a call: band-limiting, packet loss, jitter.

Packets are 20 ms (160 samples at 8 kHz), the usual RTP packet size for
G.711 and AMR on Indian SIP trunks and mobile networks.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import butter, sosfilt

SR = 8000
FRAME = 160  # 20 ms


def telephone_band(x: np.ndarray, sr: int, low_hz: float = 300.0, high_hz: float = 3400.0) -> np.ndarray:
    """The classic 300 to 3400 Hz telephone passband. Applied before going to 8 kHz.

    Removing everything below 300 Hz is why male voices sound thin on a phone,
    and removing everything above 3.4 kHz is why "s" and "f" blur together
    (and why "saath" vs "faat" or "chhe" vs "sat" can be misheard).
    """
    high_hz = min(high_hz, 0.45 * sr)
    sos = butter(4, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def gilbert_elliott_mask(n_frames: int, loss_rate: float, mean_burst: float, rng: np.random.Generator) -> np.ndarray:
    """Bursty packet loss. Real networks lose packets in clumps, not one at a time.

    Two states, Good (no loss) and Bad (every packet lost). `mean_burst` is the
    average number of consecutive lost packets; `loss_rate` the long-run share.
    Returns a bool array, True = packet lost.
    """
    if loss_rate <= 0 or n_frames == 0:
        return np.zeros(n_frames, bool)
    loss_rate = min(loss_rate, 0.95)
    r = 1.0 / max(mean_burst, 1.0)            # P(bad -> good)
    p = loss_rate * r / (1.0 - loss_rate)      # P(good -> bad), gives the target loss rate
    p = min(p, 1.0)
    lost = np.zeros(n_frames, bool)
    bad = rng.random() < loss_rate
    draws = rng.random(n_frames)
    for i in range(n_frames):
        lost[i] = bad
        bad = (draws[i] >= r) if bad else (draws[i] < p)
    return lost


def jitter_late_mask(n_frames: int, jitter_ms: float, buffer_ms: float, rng: np.random.Generator) -> np.ndarray:
    """Packets that arrive after the jitter buffer's playout deadline are dropped.

    Each packet's extra delay is drawn from an exponential with mean `jitter_ms`
    (network delay has a long right tail). A fixed buffer of `buffer_ms` absorbs
    most of it; anything later is as good as lost. The late share is therefore
    about exp(-buffer_ms / jitter_ms): 0.25% for 10/60, 5% for 20/60.
    """
    if jitter_ms <= 0 or n_frames == 0:
        return np.zeros(n_frames, bool)
    extra = rng.exponential(jitter_ms, n_frames)
    return extra > buffer_ms


def conceal(x: np.ndarray, lost: np.ndarray, method: str = "repeat") -> np.ndarray:
    """Fill lost 20 ms frames.

    - "zero": silence, what a phone without concealment does (clicks and gaps).
    - "repeat": repeat the last pitch period with fading, in the spirit of
      G.711 Appendix I. Sounds like a robotic stutter on longer bursts, which
      is realistic. Fades to silence after about 60 ms of continuous loss.
    """
    y = x.astype(np.float32).copy()
    if not lost.any():
        return y
    fade = np.linspace(0, 1, 8, dtype=np.float32)  # 1 ms crossfades
    run = 0
    for i, is_lost in enumerate(lost):
        start, end = i * FRAME, min((i + 1) * FRAME, len(y))
        if start >= len(y):
            break
        if not is_lost:
            if run and end - start >= len(fade):  # fade back in after a gap
                y[start:start + len(fade)] *= fade
            run = 0
            continue
        run += 1
        if method == "zero" or start < 2 * FRAME:
            y[start:end] = 0.0
            continue
        history = y[max(0, start - 3 * FRAME):start]
        period = _pitch_period(history)
        cycle = history[-period:]
        reps = np.tile(cycle, int(np.ceil(FRAME / period)) + 1)[: end - start]
        gain = max(0.0, 1.0 - 0.33 * run)  # ~0.67, 0.33, 0 for 1st, 2nd, 3rd lost frame
        y[start:end] = reps * gain
        if run == 1:
            y[start:start + len(fade)] = y[start:start + len(fade)] * fade + history[-1] * (1 - fade)
    return y


def _pitch_period(history: np.ndarray, sr: int = SR) -> int:
    """Autocorrelation pitch estimate in the 66 to 400 Hz range."""
    lo, hi = int(sr / 400), int(sr / 66)
    seg = history[-2 * hi:] if len(history) >= 2 * hi else history
    if len(seg) <= hi or not np.any(seg):
        return FRAME
    seg = seg - seg.mean()
    ac = np.correlate(seg, seg, mode="full")[len(seg) - 1:]
    return int(lo + np.argmax(ac[lo:hi]))


@dataclass
class LossReport:
    random_loss: float
    late_loss: float
    total_loss: float
    longest_burst_ms: int


def summarize(lost_random: np.ndarray, lost_late: np.ndarray) -> LossReport:
    total = lost_random | lost_late
    longest = run = 0
    for v in total:
        run = run + 1 if v else 0
        longest = max(longest, run)
    n = max(len(total), 1)
    return LossReport(
        random_loss=float(lost_random.sum() / n),
        late_loss=float((lost_late & ~lost_random).sum() / n),
        total_loss=float(total.sum() / n),
        longest_burst_ms=int(longest * 20),
    )
