"""Turn-taking metrics from a call's events.json.

All times are seconds from the start of the call. An "agent segment" is a
stretch where the agent's audio was voiced (from the runner's VAD on what the
agent actually played).

- false cut-off: the agent started talking during one of the caller's
  deliberate mid-sentence pauses (or within `grace_s` after it, before the
  caller could resume), on a `wait_for_me` turn.
- talk-over: the agent started talking anywhere inside a caller turn that is not a barge-in.
- backchannel stop: the agent was talking when the caller said "haanji" and stopped
  within `stop_window_s` (its segment ended or it sent a `clear`).
- barge-in response time: from the start of a barge-in until the agent stopped;
  counted as a failure if it took longer than `yield_limit_s` or never happened.
- response latency: from the end of a caller turn to the start of the agent's next segment.
- self-interruption: the agent cut itself off (`clear`) with no caller speech nearby, typically
  because it heard its own voice echoing back from a speakerphone.
"""

from __future__ import annotations

import numpy as np


def score_turns(events: dict, grace_s: float = 0.25, stop_window_s: float = 1.2, yield_limit_s: float = 1.5) -> dict:
    turns = events["caller_turns"]
    segs = [tuple(s) for s in events["agent_segments"]]
    clears = list(events.get("clears", []))
    starts = sorted(s for s, _ in segs)

    def active_at(t: float):
        for s, e in segs:
            if s <= t < e:
                return (s, e)
        return None

    uses_clear = bool(clears)

    def stopped_after(t: float, window: float | None = None):
        """When did the agent stop talking after t. Agents that send `clear` when interrupted are judged by
        their clears (so finishing a sentence naturally is never mistaken for stopping); for agents that
        never send one, the end of the voiced segment is used instead (marked approximate)."""
        if uses_clear:
            later = [c for c in clears if c >= t and (window is None or c - t <= window)]
            return min(later) if later else None
        seg = active_at(t)
        return seg[1] if seg else None

    out = {"false_cutoffs": [], "talk_overs": [], "backchannel_stops": [], "backchannels": 0,
           "barge_ins": [], "latencies": []}
    for i, tr in enumerate(turns):
        kind = tr["kind"]
        if kind == "respond":
            for a, b in tr["pauses"]:
                hits = [s for s in starts if a <= s < b + grace_s]
                if hits and tr["expect"] == "wait_for_me":
                    out["false_cutoffs"].append({"beat": tr["beat"], "pause": [a, b], "agent_started": hits[0]})
            in_pause = lambda s0: any(pa <= s0 < pb + grace_s for pa, pb in tr["pauses"])
            overs = [s for s in starts if tr["start"] + 0.2 <= s < tr["end"] and not in_pause(s)]
            if overs:
                out["talk_overs"].append({"beat": tr["beat"], "agent_started": overs[0]})
            nxt = [s for s in starts if s >= tr["end"]]
            following = [t["start"] for t in turns[i + 1:] if t["kind"] == "respond"]
            if nxt and (not following or nxt[0] < following[0]):
                out["latencies"].append(round(nxt[0] - tr["end"], 3))
        elif kind == "backchannel":
            out["backchannels"] += 1
            stop = stopped_after(tr["start"], stop_window_s)
            if stop is not None and not uses_clear:
                # without clears, a segment that ends soon after "haanji" may just be the sentence ending;
                # only count it as a stop if the agent started talking again before the caller's next turn
                nxt_turn = min([t["start"] for t in turns[i + 1:] if t["kind"] == "respond"], default=1e9)
                if not [s0 for s0 in starts if stop < s0 < nxt_turn]:
                    stop = None
            if active_at(tr["start"]) and stop is not None and stop - tr["start"] <= stop_window_s:
                out["backchannel_stops"].append({"beat": tr["beat"], "stopped_after_s": round(stop - tr["start"], 3)})
        elif kind == "barge_in":
            stop = stopped_after(tr["start"], 10.0)
            if stop is None and not uses_clear:
                stop = None
            elif stop is None:
                seg = active_at(tr["start"])          # a clear-using agent that just finished its sentence
                stop = seg[1] if seg else None
            took = round(stop - tr["start"], 3) if stop is not None else None
            out["barge_ins"].append({"beat": tr["beat"], "yield_s": took,
                                     "ok": took is not None and took <= yield_limit_s})
    # the agent stopped itself (a clear) with no caller sound in the second before: usually its own echo
    caller_spans = [(t["start"], t["end"]) for t in turns]
    out["self_interruptions"] = [c for c in clears if not any(a - 0.2 <= c <= b + 1.0 for a, b in caller_spans)]
    lat = out["latencies"]
    # a turn the polite caller was cut off in shows up in several parts; count each scripted turn once
    n_pause_turns = len({t["beat"] for t in turns if t["kind"] == "respond" and t["expect"] == "wait_for_me" and t["pauses"]})
    out["summary"] = {
        "false_cutoff_rate": round(len({c["beat"] for c in out["false_cutoffs"]}) / n_pause_turns, 3) if n_pause_turns else None,
        "backchannel_stop_rate": round(len(out["backchannel_stops"]) / out["backchannels"], 3) if out["backchannels"] else None,
        "barge_in_success_rate": round(np.mean([b["ok"] for b in out["barge_ins"]]), 3) if out["barge_ins"] else None,
        "barge_in_yield_p50_s": _pct([b["yield_s"] for b in out["barge_ins"] if b["yield_s"] is not None], 50),
        "latency_p50_s": _pct(lat, 50),
        "latency_p95_s": _pct(lat, 95),
        "talk_overs": len(out["talk_overs"]),
        "self_interruptions": len(out["self_interruptions"]),
        "stop_detection": "clear messages" if uses_clear else "end of voiced audio (approximate)",
    }
    return out


def _pct(xs, q):
    return round(float(np.percentile(xs, q)), 3) if xs else None
