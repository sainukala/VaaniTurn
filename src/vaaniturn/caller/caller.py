"""The synthetic caller: turns a scenario into spoken turns with ground-truth timing.

    caller = Caller(scenario, MacSayTTS(), seed=3)
    for exchange in caller.exchanges(agent_reply_fn):
        ...

Each `Turn` carries the clean 16 kHz audio and the facts a scorer needs: where
the deliberate mid-sentence pauses are, which entities were spoken, and what a
good agent does (keep talking over a backchannel, yield to a barge-in, wait
through a pause).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np

from .. import audio
from ..phoneline import PhoneLineConfig, degrade
from .brain import ScriptedBrain
from .scenario import Beat, Scenario, expand_line
from .tts import SR, TTS

REACTION_S = {"calm": (0.5, 0.9), "hesitant": (0.9, 1.6), "rushed": (0.2, 0.5)}
WORD_GAP_S = 0.06


@dataclass
class Turn:
    beat_id: str
    kind: str                       # respond | backchannel | barge_in
    text: str                       # final wording with entities filled in (pause tags removed)
    audio: np.ndarray               # clean, 16 kHz mono
    sr: int
    start_s: float                  # respond: reaction delay after agent stops; others: offset after agent starts
    expect: str
    expect_entity: list[str]
    pauses: list[tuple[float, float]] = field(default_factory=list)   # (start, end) inside `audio`
    entities: dict[str, str] = field(default_factory=dict)            # key -> ground-truth value spoken here
    segments: list = field(default_factory=list)                      # the speech/pause plan it was built from
    speed: float = 1.0

    @property
    def duration_s(self) -> float:
        return len(self.audio) / self.sr

    def through_phone(self, config: PhoneLineConfig, seed: int = 0, far_end: np.ndarray | None = None,
                      far_end_sr: int | None = None) -> np.ndarray:
        """This turn as the agent hears it (8 kHz)."""
        return degrade(self.audio, self.sr, config, seed=seed, far_end=far_end, far_end_sr=far_end_sr).audio


@dataclass
class Exchange:
    respond: Turn
    interjections: list[Turn]       # backchannels / barge-ins that happen during the agent's reply


class Caller:
    def __init__(self, scenario: Scenario, tts: TTS, seed: int = 0, brain: ScriptedBrain | None = None,
                 recordings: str | None = None):
        """`recordings`: a folder of a real person's recordings (see recorded.py); lines found there are
        played instead of the synthetic voice, always using the scenario's first wording."""
        self.recordings = recordings
        self.scenario = scenario
        self.tts = tts
        self.seed = seed
        self.brain = brain or ScriptedBrain()
        self.rng = random.Random(f"{scenario.id}:{seed}")
        self.history: list[dict[str, str]] = []

    # -------------------------------------------------------------- one turn --
    def render_beat(self, beat: Beat) -> Turn:
        if self.recordings:
            from .recorded import find_pauses, find_recording, load_recording

            path = find_recording(self.recordings, self.scenario.id, beat.id)
            if path is not None:
                return self._recorded_turn(beat, load_recording(path), find_pauses)
        line = self.brain.say(beat, self.scenario, self.rng, self.history)
        segments = expand_line(line, self.scenario, self.rng)
        speed = self.scenario.persona.speech_rate
        x, pauses = assemble(segments, self.tts, speed)
        entities = {k: self.scenario.entities[k].value for k in _entities_in(line)}
        spoken_text = " ".join(s.text for s in segments if s.kind == "speech")
        if beat.kind == "respond":
            lo, hi = REACTION_S.get(self.scenario.persona.style, REACTION_S["calm"])
            start = round(self.rng.uniform(lo, hi) if beat.delay_s is None else beat.delay_s * self.rng.uniform(0.8, 1.2), 2)
        else:
            start = beat.offset_s
        if beat.kind == "respond":  # backchannels and barge-ins are not turns the agent replies to
            self.history.append({"who": "caller", "text": spoken_text})
        return Turn(beat.id, beat.kind, spoken_text, x, SR, start, beat.expect, list(beat.expect_entity),
                    pauses, entities, segments=segments, speed=speed)

    def _recorded_turn(self, beat: Beat, x: np.ndarray, find_pauses) -> Turn:
        line = beat.say[0]
        text = " ".join(s.text for s in expand_line(line, self.scenario, random.Random(0)) if s.kind == "speech")
        entities = {k: self.scenario.entities[k].value for k in _entities_in(line)}
        if beat.kind == "respond":
            lo, hi = REACTION_S.get(self.scenario.persona.style, REACTION_S["calm"])
            start = round(self.rng.uniform(lo, hi), 2)
            self.history.append({"who": "caller", "text": text})
        else:
            start = beat.offset_s
        return Turn(beat.id, beat.kind, text, x, SR, start, beat.expect, list(beat.expect_entity),
                    find_pauses(x) if beat.kind == "respond" else [], entities)

    # ------------------------------------------------------------- the call --
    def exchanges(self, agent_reply: Callable[[list[dict[str, str]]], str] | None = None) -> Iterator[Exchange]:
        """Walk the script. `agent_reply(history)` is called after each caller turn; its text feeds the brain's
        context. Backchannel and barge-in beats that follow a `respond` beat in the script belong to the agent
        reply that comes after it."""
        beats = self.scenario.beats
        i = 0
        while i < len(beats):
            respond = self.render_beat(beats[i])
            i += 1
            inter: list[Turn] = []
            while i < len(beats) and beats[i].kind != "respond":
                inter.append(self.render_beat(beats[i]))
                i += 1
            yield Exchange(respond, inter)
            if agent_reply is not None:
                self.history.append({"who": "agent", "text": agent_reply(self.history)})

    def record_agent(self, text: str) -> None:
        self.history.append({"who": "agent", "text": text})


def assemble(segments, tts: TTS, speed: float = 1.0) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Speak each speech segment and insert exact silences for pauses. Returns (audio, pause spans)."""
    parts: list[np.ndarray] = []
    pauses: list[tuple[float, float]] = []
    t = 0.0
    prev_speech = False
    for seg in segments:
        if seg.kind == "pause":
            if parts:  # a pause before any speech is not a hesitation
                pauses.append((t, t + seg.seconds))
            parts.append(np.zeros(int(seg.seconds * SR), np.float32))
            t += seg.seconds
            prev_speech = False
        else:
            if prev_speech:
                parts.append(np.zeros(int(WORD_GAP_S * SR), np.float32))
                t += WORD_GAP_S
            x = tts.synthesize(seg.text, speed, seg.hint)
            parts.append(x)
            t += len(x) / SR
            prev_speech = True
    if pauses and segments and segments[-1].kind == "pause":  # trailing pause: not part of the ground truth
        pauses = pauses[:-1]
    return (np.concatenate(parts) if parts else np.zeros(1, np.float32)), pauses


def _entities_in(line: str) -> list[str]:
    from .scenario import PLACEHOLDER

    return [m.group(1) for m in PLACEHOLDER.finditer(line)]
