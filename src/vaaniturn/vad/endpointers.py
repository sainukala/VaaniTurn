"""Three ways to decide "the caller has finished", all fed 8 kHz audio 20 ms at a time.

- ``EnergyEndpointer``: written from scratch here. Voice = frame energy well above a
  running noise-floor estimate; end of turn = `endpoint_s` of continuous non-voice.
- ``SileroEndpointer``: Silero VAD (a small neural voice detector) + the same silence timer.
  This is what most voice-agent stacks do by default.
- ``SmartTurnEndpointer``: Silero to notice a short pause, then the Smart Turn v3 model
  listens to the whole utterance so far and judges whether it *sounds* finished
  (intonation, a trailing "uhh", an unfinished number). Falls back to a long timeout.

Silero and Smart Turn come from Pipecat's bundled ONNX models (needs the .venv-agent
environment, see README).
"""

from __future__ import annotations

import numpy as np

from ..call.vad import EnergyVAD

SR = 8000
FRAME = 160


class EnergyEndpointer:
    name = "energy (from scratch)"

    def __init__(self, endpoint_s: float = 0.8, margin_db: float = 9.0):
        self.endpoint_s = endpoint_s
        self.vad = EnergyVAD(-50.0, onset_frames=3, hangover_frames=1, adaptive_margin_db=margin_db)
        self.reset()

    def reset(self):
        self.vad.active = False
        self.in_speech = False
        self.silence = 0.0

    def step(self, frame: np.ndarray) -> tuple[bool, bool]:
        """Returns (speech started now, turn ended now)."""
        voice = self.vad.update(frame)
        started = ended = False
        if voice:
            self.silence = 0.0
            if not self.in_speech:
                self.in_speech, started = True, True
        elif self.in_speech:
            self.silence += FRAME / SR
            if self.silence >= self.endpoint_s:
                self.in_speech, ended = False, True
        return started, ended


class SileroEndpointer:
    name = "Silero VAD"

    def __init__(self, endpoint_s: float = 0.8, threshold: float = 0.5):
        from pipecat.audio.vad.silero import SileroVADAnalyzer

        self.vad = SileroVADAnalyzer(sample_rate=SR)
        self.vad.set_sample_rate(SR)
        self.chunk = self.vad.num_frames_required()
        self.endpoint_s = endpoint_s
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.buf = np.zeros(0, np.float32)
        self.in_speech = False
        self.silence = 0.0
        self.voice = False
        self.onset = 0

    def _voice(self, frame: np.ndarray) -> bool:
        self.buf = np.concatenate([self.buf, frame])
        while len(self.buf) >= self.chunk:
            c, self.buf = self.buf[: self.chunk], self.buf[self.chunk:]
            conf = self.vad.voice_confidence((np.clip(c, -1, 1) * 32767).astype("<i2").tobytes())
            self.voice = conf >= self.threshold
        return self.voice

    def step(self, frame: np.ndarray) -> tuple[bool, bool]:
        voice = self._voice(frame)
        started = ended = False
        if voice:
            self.silence = 0.0
            self.onset += 1
            if not self.in_speech and self.onset >= 3:      # 60 ms of voice to start, like Pipecat's start_secs
                self.in_speech, started = True, True
        else:
            self.onset = 0
            if self.in_speech:
                self.silence += FRAME / SR
                if self.silence >= self.endpoint_s:
                    self.in_speech, ended = False, True
        return started, ended


class SmartTurnEndpointer(SileroEndpointer):
    name = "Silero + Smart Turn v3"

    def __init__(self, pause_s: float = 0.2, fallback_s: float = 3.0, threshold: float = 0.5):
        super().__init__(endpoint_s=fallback_s)
        from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3

        self.st = LocalSmartTurnAnalyzerV3(sample_rate=SR)
        if hasattr(self.st, "set_sample_rate"):
            self.st.set_sample_rate(SR)
        self.pause_s = pause_s
        self.st_threshold = threshold
        self.calls = 0

    def reset(self):
        super().reset()
        self.utt = []
        self.checked = False

    def step(self, frame: np.ndarray) -> tuple[bool, bool]:
        started, ended = super().step(frame)
        if self.in_speech or ended:
            self.utt.append(frame)
        if started:
            self.utt = [frame]
            self.checked = False
        if self.in_speech and self.silence == 0.0:
            self.checked = False
        if self.in_speech and not self.checked and self.silence >= self.pause_s:
            self.checked = True
            self.calls += 1
            prob = self.st._predict_endpoint(np.concatenate(self.utt))["probability"]
            if prob > self.st_threshold:
                self.in_speech = False
                return started, True
        return started, ended
