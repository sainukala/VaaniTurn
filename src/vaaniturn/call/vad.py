"""A small streaming energy VAD, used to follow the agent's voice during a call.

The agent's audio is clean synthetic speech, so a plain energy detector with a
short hangover is reliable for knowing when the agent starts and stops talking.
(Caller-side VADs are what VaaniTurn *tests*; see vaaniturn.vad for those.)
"""

from __future__ import annotations

import numpy as np


class EnergyVAD:
    def __init__(self, threshold_dbfs: float = -45.0, onset_frames: int = 2, hangover_frames: int = 15,
                 adaptive_margin_db: float | None = None):
        """`adaptive_margin_db`: if set, a frame only counts as voice when it is also this many dB above
        a running estimate of the background noise floor (needed on noisy phone lines)."""
        self.threshold = threshold_dbfs
        self.margin = adaptive_margin_db
        self.floor = -60.0
        self._recent: list[float] = []
        self.onset_frames = onset_frames
        self.hangover_frames = hangover_frames
        self.active = False
        self._above = 0
        self._below = 0

    def update(self, frame: np.ndarray) -> bool:
        level = 10 * np.log10(np.mean(np.square(frame, dtype=np.float64)) + 1e-12)
        threshold = self.threshold
        if self.margin is not None:
            # noise floor = 30th percentile of the last 3 s of frame levels (robust to speech-like noise)
            self._recent.append(level)
            if len(self._recent) > 150:
                self._recent.pop(0)
            self.floor = float(np.percentile(self._recent, 30))
            threshold = max(threshold, self.floor + self.margin)
        if level > threshold:
            self._above += 1
            self._below = 0
            if not self.active and self._above >= self.onset_frames:
                self.active = True
        else:
            self._above = 0
            self._below += 1
            if self.active and self._below >= self.hangover_frames:
                self.active = False
        return self.active
