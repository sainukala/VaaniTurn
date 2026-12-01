"""The call runner: plays a scenario to a live agent and records everything with 20 ms timing.

The caller follows the conversation the way a person would:

- It waits for the agent's greeting; if none comes within `first_wait_s`, it speaks first.
- It answers once the agent has been quiet for `turn_gap_s` (the agent's turn is over),
  plus the persona's reaction time. If the agent never replies, it carries on after
  `reply_timeout_s`.
- Backchannels and barge-ins are played `offset_s` after the agent starts its reply,
  and only if the agent is still talking then.
- It keeps talking through its own pauses even if the agent jumps in: that is the
  failure being measured, not something to recover from.

Output (in `out_dir`):
    call.wav        stereo, 8 kHz: left = what the agent heard, right = what the agent said
    events.json     every caller turn (with its pauses, entities and expectation), every agent
                    speech segment, every `clear`, with times in seconds from call start
    meta.json       scenario, seed, phone line, connector, simplifications applied
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from .. import audio
from ..caller import Caller
from ..phoneline import PhoneLineConfig, degrade
from . import uplink as up
from .connectors import Connector
from .vad import EnergyVAD

SR = 8000
FRAME = 160
DT = FRAME / SR


@dataclass
class CallerTurnEvent:
    beat: str
    kind: str
    expect: str
    text: str
    start: float
    end: float
    pauses: list[tuple[float, float]]
    entities: dict[str, str]
    agent_speaking_at_start: bool = False
    part: str = ""          # "" whole turn; "interrupted" caller stopped for the agent; "resumed" the rest, said later


@dataclass
class CallRecord:
    scenario: str
    seed: int
    caller_turns: list[CallerTurnEvent] = field(default_factory=list)
    agent_segments: list[tuple[float, float]] = field(default_factory=list)
    clears: list[float] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)   # interjections not played, and why
    duration_s: float = 0.0
    ended_by: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _Scheduled:
    turn: Any
    frames: np.ndarray
    kind: str


class CallRunner:
    def __init__(self, caller: Caller, connector: Connector, line: PhoneLineConfig, seed: int = 0,
                 first_wait_s: float = 2.5, turn_gap_s: float = 0.8, reply_timeout_s: float = 10.0,
                 max_call_s: float = 240.0, tail_s: float = 8.0, polite: bool = False):
        """`polite`: when the agent starts talking over the caller, the caller stops (as people do), waits for
        the agent to finish, then continues from the start of the phrase it was in. Off by default so the
        caller's timing is identical for every agent; on, recordings show the interruption unambiguously."""
        self.caller = caller
        self.conn = connector
        self.line = line
        self.seed = seed
        self.first_wait_s = first_wait_s
        self.turn_gap_s = turn_gap_s
        self.reply_timeout_s = reply_timeout_s
        self.max_call_s = max_call_s
        self.tail_s = tail_s
        self.polite = polite

    # ------------------------------------------------------------ preparing --
    def _prepare(self):
        exchanges = list(self.caller.exchanges())
        speech_cfg = up.speech_only(self.line)
        prepared = []
        levels = []
        for i, ex in enumerate(exchanges):
            items = []
            for j, turn in enumerate([ex.respond] + ex.interjections):
                x = degrade(turn.audio, turn.sr, speech_cfg, seed=self.seed * 1000 + i * 10 + j).audio
                items.append(_Scheduled(turn, x, turn.kind))
                levels.append(audio.active_level(turn.audio, turn.sr))
            prepared.append(items)
        caller_level = float(np.median(levels)) if levels else 1e-3
        return prepared, caller_level

    # ----------------------------------------------------------------- run --
    async def run(self, out_dir: str | Path) -> CallRecord:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        prepared, caller_level = self._prepare()
        bed = up.noise_bed(self.line, min(self.max_call_s, 300), caller_level, self.seed)
        echo = up.EchoPath(self.line, caller_level, self.seed)
        rec = CallRecord(self.caller.scenario.id, self.seed)
        agent_vad = EnergyVAD(-36.0, onset_frames=2, hangover_frames=10)  # agent audio is clean TTS; some platforms add a -45 dBFS noise floor

        playout = np.zeros(0, np.float32)
        marks: list[tuple[int, str]] = []        # (sample index in playout, mark name)
        up_rec, down_rec = [], []
        speaking: np.ndarray | None = None       # caller audio still to send
        speaking_evt: CallerTurnEvent | None = None
        agent_on = False
        agent_seg_start = 0.0
        agent_spoke_since_turn = False
        last_agent_voice = -1e9
        reply_onset: float | None = None
        caller_turn_end = 0.0
        pending_inter: list[_Scheduled] = []
        respond_at: float | None = None
        ex_idx = 0
        done_at: float | None = None
        speaking_item: _Scheduled | None = None    # what the caller is saying now, and from which second of it
        speaking_base = 0.0
        pending_resume: tuple[_Scheduled, float] | None = None

        await self.conn.open()
        t0 = time.monotonic()
        n = 0
        try:
            while True:
                t = n * DT
                # ---------- agent audio in ----------
                inc = await self.conn.tick(self._uplink_frame(speaking, bed, n, echo, down_rec))
                if speaking is not None:
                    speaking = speaking[FRAME:] if len(speaking) > FRAME else None
                    if speaking is None and speaking_evt is not None:
                        speaking_evt.end = round(t + DT, 3)
                        caller_turn_end = t
                        if agent_on and speaking_evt.kind == "respond" and reply_onset is None:
                            reply_onset = t    # the agent was already talking when the caller finished
                        speaking_evt = None
                if inc.clear:
                    playout = np.zeros(0, np.float32)
                    marks = []
                    rec.clears.append(round(t, 3))
                for chunk in inc.audio:
                    playout = np.concatenate([playout, chunk.astype(np.float32)])
                for name in inc.marks:
                    marks.append((len(playout), name))
                frame, playout = playout[:FRAME], playout[FRAME:]
                if len(frame) < FRAME:
                    frame = np.concatenate([frame, np.zeros(FRAME - len(frame), np.float32)])
                if marks:
                    still = []
                    for pos, name in marks:
                        if pos <= FRAME:
                            await self.conn.mark_played(name)
                        else:
                            still.append((pos - FRAME, name))
                    marks = still
                down_rec.append(frame)

                # ---------- follow the agent ----------
                was_on = agent_on
                agent_on = agent_vad.update(frame)
                if agent_on:
                    last_agent_voice = t
                if agent_on and not was_on:
                    agent_seg_start = t - DT * agent_vad.onset_frames
                    agent_spoke_since_turn = True
                    if (self.polite and speaking is not None and speaking_evt is not None
                            and speaking_evt.kind == "respond" and t - speaking_evt.start > 0.3):
                        pos = speaking_base + (t - speaking_evt.start)       # seconds into this turn's audio
                        resume = self._resume_point(speaking_item.turn.pauses, pos)
                        speaking_evt.end = round(t, 3)
                        speaking_evt.part = "interrupted"
                        speaking_evt.pauses = [p for p in speaking_evt.pauses if p[0] < t]
                        if len(speaking_item.frames) / SR - resume > 0.3:
                            pending_resume = (speaking_item, resume)
                        speaking, speaking_evt = None, None
                        caller_turn_end = t
                    if reply_onset is None and speaking is None:
                        reply_onset = agent_seg_start
                if was_on and not agent_on:
                    rec.agent_segments.append((round(agent_seg_start, 3), round(t - DT * agent_vad.hangover_frames, 3)))

                # ---------- caller decisions ----------
                if speaking is None and pending_resume is not None:
                    # polite caller: pick up again once the agent has had its say
                    if not agent_on and t - last_agent_voice >= self.turn_gap_s:
                        item, resume = pending_resume
                        pending_resume = None
                        speaking, speaking_evt = self._start(item, t, rec, agent_on, offset=resume)
                        speaking_item, speaking_base = item, resume
                        reply_onset = None
                        agent_spoke_since_turn = False
                if speaking is None and pending_resume is None:
                    # interjections during the agent's reply
                    if pending_inter and reply_onset is not None:
                        nxt = pending_inter[0]
                        if t >= reply_onset + nxt.turn.start_s:
                            pending_inter.pop(0)
                            if agent_on:
                                speaking, speaking_evt = self._start(nxt, t, rec, agent_on)
                                speaking_item, speaking_base = nxt, 0.0
                            else:
                                rec.skipped.append({"beat": nxt.turn.beat_id, "at": round(t, 3),
                                                    "why": "agent was not speaking at the planned moment"})
                    if pending_inter and reply_onset is None and t - caller_turn_end >= self.reply_timeout_s:
                        for it in pending_inter:
                            rec.skipped.append({"beat": it.turn.beat_id, "at": round(t, 3),
                                                "why": "agent never replied, so there was nothing to interrupt"})
                        pending_inter = []
                    # the next main turn (only once this exchange's interjections are played or skipped)
                    if speaking is None and not pending_inter and ex_idx < len(prepared):
                        if respond_at is None:
                            first = ex_idx == 0 and caller_turn_end == 0.0
                            quiet_for = t - last_agent_voice
                            if first and not agent_spoke_since_turn and t >= self.first_wait_s:
                                respond_at = t
                            elif agent_spoke_since_turn and not agent_on and quiet_for >= self.turn_gap_s:
                                respond_at = t + prepared[ex_idx][0].turn.start_s
                            elif not first and not agent_spoke_since_turn and t - caller_turn_end >= self.reply_timeout_s:
                                respond_at = t
                                rec.skipped.append({"beat": prepared[ex_idx][0].turn.beat_id, "at": round(t, 3),
                                                    "why": "agent did not reply; caller carried on"})
                        if respond_at is not None and t >= respond_at:
                            items = prepared[ex_idx]
                            ex_idx += 1
                            speaking, speaking_evt = self._start(items[0], t, rec, agent_on)
                            speaking_item, speaking_base = items[0], 0.0
                            pending_inter = list(items[1:])
                            respond_at = None
                            reply_onset = None
                            agent_spoke_since_turn = False
                    if ex_idx >= len(prepared) and speaking is None and not pending_inter and done_at is None \
                            and pending_resume is None:
                        done_at = t
                # ---------- end of call ----------
                if done_at is not None and (t - done_at >= self.tail_s or
                                            (agent_spoke_since_turn and not agent_on and t - last_agent_voice >= 2.0)):
                    rec.ended_by = "script finished"
                    break
                if t >= self.max_call_s:
                    rec.ended_by = "time limit"
                    break
                if inc.closed:
                    rec.ended_by = "agent hung up"
                    break
                n += 1
                if self.conn.realtime:
                    lag = t0 + n * DT - time.monotonic()
                    if lag > 0:
                        await asyncio.sleep(lag)
        finally:
            await self.conn.close()
        if agent_on:
            rec.agent_segments.append((round(agent_seg_start, 3), round(n * DT, 3)))
        if speaking_evt is not None:
            speaking_evt.end = round(n * DT, 3)
        rec.duration_s = round(n * DT, 3)
        self._save(out, rec, up_rec=self._uplink_log, down_rec=down_rec)
        return rec

    # ------------------------------------------------------------- helpers --
    def _start(self, item: _Scheduled, t: float, rec: CallRecord, agent_on: bool, offset: float = 0.0):
        turn = item.turn
        t = t + DT   # its first frame goes out on the next tick
        frames = item.frames[int(offset * SR):]
        pauses = [(round(t + a - offset, 3), round(t + b - offset, 3)) for a, b in turn.pauses if a >= offset]
        evt = CallerTurnEvent(turn.beat_id, turn.kind, turn.expect, turn.text, round(t, 3),
                              round(t + len(frames) / SR, 3), pauses, dict(turn.entities),
                              agent_speaking_at_start=agent_on, part="resumed" if offset > 0 else "")
        rec.caller_turns.append(evt)
        return frames.copy(), evt

    @staticmethod
    def _resume_point(pauses: list[tuple[float, float]], pos: float) -> float:
        """Where a person picks up after being cut off: the end of the pause they were in, or the start of
        the phrase they were saying (repeating it), or the beginning."""
        for a, b in pauses:
            if a <= pos < b:
                return b
        ends = [b for a, b in pauses if b <= pos]
        return max(ends) if ends else 0.0

    _uplink_log: list[np.ndarray]

    def _uplink_frame(self, speaking, bed, n, echo, down_rec) -> np.ndarray:
        if not hasattr(self, "_uplink_log") or n == 0:
            self._uplink_log = []
        speech = np.zeros(FRAME, np.float32)
        if speaking is not None:
            s = speaking[:FRAME]
            speech[: len(s)] = s
        i = (n * FRAME) % max(len(bed) - FRAME, 1)
        noise = bed[i:i + FRAME] if len(bed) >= FRAME else np.zeros(FRAME, np.float32)
        last_agent = down_rec[-1] if down_rec else np.zeros(FRAME, np.float32)
        x = np.clip(speech + noise + echo.frame(last_agent), -1, 1).astype(np.float32)
        self._uplink_log.append(x)
        return x

    def _save(self, out: Path, rec: CallRecord, up_rec, down_rec) -> None:
        upl = np.concatenate(up_rec) if up_rec else np.zeros(1, np.float32)
        dn = np.concatenate(down_rec) if down_rec else np.zeros(1, np.float32)
        m = max(len(upl), len(dn))
        stereo = np.zeros((m, 2), np.float32)
        stereo[: len(upl), 0] = upl
        stereo[: len(dn), 1] = dn
        sf.write(str(out / "call.wav"), np.clip(stereo, -1, 1), SR, subtype="PCM_16")
        (out / "events.json").write_text(json.dumps(rec.to_json(), ensure_ascii=False, indent=2))
        meta = {"scenario": rec.scenario, "seed": rec.seed, "phone_line": self.line.to_dict(),
                "connector": type(self.conn).__name__, "caller_voice": getattr(self.caller.tts, "name", ""),
                "caller_brain": getattr(self.caller.brain, "name", ""),
                "simplifications": ["background noise is added as a continuous bed through band and codec",
                                    "packet loss applies to caller speech only",
                                    "speakerphone echo of the agent skips the codec"]}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        for name, data in getattr(self.conn, "artifacts", {}).items():   # e.g. a vendor's own transcript
            (out / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2))
