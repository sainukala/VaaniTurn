"""Run a whole scripted call against a text-level agent and write what the agent would have heard.

This is the week 2 end-to-end check: caller -> phone line -> agent -> reply ->
next caller turn. The agent here is any function from the conversation so far to
reply text (a mock, or an LLM). Real audio agents (WebSocket, Pipecat, LiveKit)
arrive with the week 3 connectors; the caller side, which is the same, is done.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

from .. import audio
from ..phoneline import PhoneLineConfig
from .caller import Caller

SECONDS_PER_WORD = 0.38   # rough speaking speed of a TTS agent, for the virtual clock


@dataclass
class Event:
    t_start: float
    t_end: float
    who: str            # caller | agent
    kind: str           # respond | backchannel | barge_in | reply
    text: str
    beat: str = ""
    expect: str = ""
    entities: dict[str, str] = field(default_factory=dict)
    pauses: list[tuple[float, float]] = field(default_factory=list)   # absolute call time
    file: str = ""


def run_text_call(caller: Caller, agent: Callable[[list[dict[str, str]]], str], line: PhoneLineConfig,
                  out_dir: str | Path, seed: int = 0) -> list[Event]:
    """Play the script on a virtual clock. Writes one 8 kHz WAV per caller turn and `timeline.json`."""
    out = Path(out_dir)
    events: list[Event] = []
    clock = 0.0
    for n, ex in enumerate(caller.exchanges(), start=1):
        # caller's main turn, after the reaction delay
        r = ex.respond
        t0 = clock + r.start_s
        events.append(_caller_event(r, t0, out, n, line, seed))
        clock = t0 + r.duration_s
        reply = agent(caller.history)
        reply_s = max(1.0, len(reply.split()) * SECONDS_PER_WORD)
        events.append(Event(clock + 0.4, clock + 0.4 + reply_s, "agent", "reply", reply))
        reply_start = clock + 0.4
        for j, it in enumerate(ex.interjections, start=1):
            events.append(_caller_event(it, reply_start + it.start_s, out, n * 10 + j, line, seed))
        clock = reply_start + reply_s
        caller.record_agent(reply)
    (out / "timeline.json").write_text(json.dumps([asdict(e) for e in events], ensure_ascii=False, indent=2))
    return events


def _caller_event(turn, t0: float, out: Path, idx: int, line: PhoneLineConfig, seed: int) -> Event:
    heard = turn.through_phone(line, seed=seed + idx)
    name = f"{idx:02d}_{turn.beat_id}.wav"
    audio.save(out / name, heard, 8000)
    return Event(round(t0, 3), round(t0 + turn.duration_s, 3), "caller", turn.kind, turn.text, turn.beat_id,
                 turn.expect, turn.entities, [(round(t0 + a, 3), round(t0 + b, 3)) for a, b in turn.pauses], name)
