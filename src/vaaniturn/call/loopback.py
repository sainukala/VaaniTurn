"""In-process stand-in voice agents with known turn-taking habits.

They don't understand words; they only decide *when* to talk and when to stop,
using an energy VAD on what they hear, which is exactly the behaviour VaaniTurn
measures. Because their habits are known, they check that the runner and the
scorer catch what they should:

- ``naive``: ends the caller's turn after 300 ms of silence and stops talking at
  the first sound. Should fail on mid-sentence pauses, backchannels and noise.
- ``careful``: waits 1.2 s of silence and only yields to 0.7 s of sustained
  speech. Should pass pauses and backchannels, and still yield to barge-ins.
- ``stubborn``: never stops talking once started. Should fail every barge-in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .vad import EnergyVAD

SR = 8000
FRAME = 160


@dataclass
class AgentHabits:
    name: str = "careful"
    endpoint_silence_ms: int = 1200      # caller silence before the agent decides the caller is done
    response_latency_ms: int = 700       # "thinking" time before it starts speaking
    barge_in_min_ms: int | None = 700    # sustained caller sound needed to stop it; None = never stops
    vad_threshold_dbfs: float = -50.0
    vad_margin_db: float = 9.0           # how far above the background noise counts as voice
    reply_s: tuple[float, float] = (3.0, 6.0)
    greets_first: bool = False


HABITS = {
    "naive": AgentHabits("naive", endpoint_silence_ms=300, response_latency_ms=400, barge_in_min_ms=60,
                         vad_margin_db=5.0),
    "careful": AgentHabits("careful"),
    "stubborn": AgentHabits("stubborn", barge_in_min_ms=None),
}


class LoopbackAgent:
    def __init__(self, habits: AgentHabits | str = "careful", seed: int = 0):
        self.habits = HABITS[habits] if isinstance(habits, str) else habits
        self.seed = seed
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.vad = EnergyVAD(self.habits.vad_threshold_dbfs, onset_frames=1, hangover_frames=1,
                             adaptive_margin_db=self.habits.vad_margin_db)
        self.queue = np.zeros(0, np.float32)
        self.heard_speech = self.habits.greets_first
        self.silence_ms = 10_000 if self.habits.greets_first else 0
        self.voice_ms = 0
        self.reply_at: int | None = None
        self.t = 0
        self._recent: list[bool] = []

    def step(self, uplink: np.ndarray) -> tuple[np.ndarray | None, bool]:
        """Hear one 20 ms frame, return (frame to play or None, clear flag)."""
        self.t += 20
        voice = self.vad.update(uplink)
        # sustained speech = voiced frames within a sliding window, so short gaps between words don't reset it
        need = self.habits.barge_in_min_ms or 0
        window = max(1, (need + 400) // 20)
        self._recent.append(voice)
        if len(self._recent) > window:
            self._recent.pop(0)
        self.voice_ms = 20 * sum(self._recent)
        self.silence_ms = 0 if voice else self.silence_ms + 20
        speaking = len(self.queue) > 0

        if speaking:
            if self.habits.barge_in_min_ms is not None and self.voice_ms >= self.habits.barge_in_min_ms:
                self.queue = np.zeros(0, np.float32)
                self.heard_speech = True
                self._recent = []
                return None, True
            out, self.queue = self.queue[:FRAME], self.queue[FRAME:]
            if len(out) < FRAME:
                out = np.concatenate([out, np.zeros(FRAME - len(out), np.float32)])
            if len(self.queue) == 0:
                self.heard_speech = False
            return out, False

        if voice:
            self.heard_speech = True
            self.reply_at = None
        if self.heard_speech and self.reply_at is None and self.silence_ms >= self.habits.endpoint_silence_ms:
            self.reply_at = self.t + self.habits.response_latency_ms
        if self.reply_at is not None and self.t >= self.reply_at:
            self.queue = self._reply_audio()
            self.reply_at = None
            self.heard_speech = False
        return None, False

    def _reply_audio(self) -> np.ndarray:
        """A voice-like signal: a pitch contour with syllable-rate loudness changes and short word gaps."""
        dur = self.rng.uniform(*self.habits.reply_s)
        t = np.arange(int(dur * SR)) / SR
        f0 = 120 + 25 * np.sin(2 * np.pi * 0.4 * t + self.rng.uniform(0, 6))
        phase = 2 * np.pi * np.cumsum(f0) / SR
        voice = sum(np.sin(k * phase) / k for k in range(1, 12))
        syll = 0.55 + 0.45 * np.sin(2 * np.pi * 4.2 * t)
        gaps = (np.sin(2 * np.pi * 0.9 * t + 1.0) > -0.92).astype(float)   # brief word gaps, all under the VAD hangover
        return (0.12 * voice * syll * gaps).astype(np.float32)
