"""Prepare what travels up the phone line from the caller.

During a live call the line is never silent: background noise continues between
the caller's sentences (that is what trips naive VADs), and on speakerphone the
agent's own voice leaks back. So the uplink is built from three parts:

    uplink(t) = caller speech (degraded) + line noise bed + echo of the agent

Caller turns go through the full phone-line chain with noise switched off; the
noise bed goes through the same band and codec on its own, at the preset's SNR
relative to the caller's speaking level. Echo is added live from the agent's
actual audio. Packet loss applies to speech frames only, and echo skips the
codec: both small simplifications, recorded in the call metadata.
"""

from __future__ import annotations

import copy

import numpy as np
from scipy.signal import fftconvolve

from .. import audio
from ..phoneline import PhoneLineConfig
from ..phoneline import acoustics, codecs, network

SR = 8000


def speech_only(config: PhoneLineConfig) -> PhoneLineConfig:
    cfg = copy.deepcopy(config)
    cfg.noise.type = None
    cfg.echo.enabled = False
    return cfg


def noise_bed(config: PhoneLineConfig, seconds: float, caller_level: float, seed: int = 0) -> np.ndarray:
    """Background noise as heard on the line (8 kHz), `seconds` long, level set by the preset's SNR."""
    n8 = int(seconds * SR)
    if not config.noise.type:
        return np.zeros(n8, np.float32)
    rng = np.random.default_rng(seed + 7919)
    n16 = int(seconds * 16000)
    noise = acoustics.make_noise(config.noise.type, n16, 16000, rng, config.noise.files)
    target = caller_level / (10 ** (config.noise.snr_db / 10))
    noise *= np.sqrt(target / (np.mean(np.square(noise, dtype=np.float64)) + 1e-12))
    if config.band:
        noise = network.telephone_band(noise, 16000)
    x = audio.resample(np.clip(noise, -1, 1), 16000, SR)
    return codecs.apply_codec(x, config.codec.name, config.codec.bitrate_kbps).audio[:n8]


class EchoPath:
    """The agent's voice coming back through the caller's loudspeaker, computed frame by frame."""

    def __init__(self, config: PhoneLineConfig, caller_level: float, seed: int = 0):
        self.enabled = config.echo.enabled
        self.ser_db = config.echo.ser_db
        self.overdrive = config.echo.overdrive
        self.caller_level = caller_level
        rng = np.random.default_rng(seed + 104729)
        rir = acoustics.room_impulse_response(SR, config.echo.rt60_s, rng)
        delay = np.zeros(int(config.echo.delay_ms * SR / 1000), np.float32)
        self.rir = np.concatenate([delay, rir])
        self.history = np.zeros(len(self.rir) + 160, np.float32)
        self.gain: float | None = None
        self._agent_power: list[float] = []

    def frame(self, agent_frame: np.ndarray) -> np.ndarray:
        if not self.enabled:
            return np.zeros_like(agent_frame)
        x = agent_frame
        if self.overdrive > 0:
            k = 1 + 10 * self.overdrive
            x = np.tanh(k * x) / np.tanh(k)
        self.history = np.concatenate([self.history[len(x):], x])
        if self.gain is None:
            p = float(np.mean(x.astype(np.float64) ** 2))
            if p > 1e-6:
                self._agent_power.append(p)
            if len(self._agent_power) < 25:      # learn the agent's level over its first ~0.5 s of speech
                return np.zeros_like(x)
            self.gain = float(np.sqrt(self.caller_level / (10 ** (self.ser_db / 10)) / np.mean(self._agent_power)))
        wet = fftconvolve(self.history, self.rir, mode="valid")
        return (self.gain * wet[-len(x):]).astype(np.float32)
