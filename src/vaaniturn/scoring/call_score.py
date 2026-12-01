"""Score one recorded call: turn-taking, entity accuracy, task success, and a list of failures.

    score = score_call("runs/calls/emi_reminder_mobile_typical_s0", judge=OllamaJudge())

Writes score.json next to the recording. Every failure carries a time span, so the
report can play exactly that moment of the call.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..caller.scenario import load_scenarios
from .entities import readback
from .transcribe import agent_turns
from .turns import score_turns

SLOW_S = 3.0


def _unverified(manifest: str | Path | None) -> set[str]:
    if not manifest or not Path(manifest).exists():
        return set()
    data = json.loads(Path(manifest).read_text(encoding="utf-8"))
    return {k for rep in data.get("report", {}).values() for k, v in rep.items() if not v.get("ok")}


def score_call(call_dir: str | Path, scenarios_dir: str = "scenarios", judge=None,
               manifest: str | Path | None = None, transcribe: bool = True) -> dict:
    call_dir = Path(call_dir)
    events = json.loads((call_dir / "events.json").read_text(encoding="utf-8"))
    meta = json.loads((call_dir / "meta.json").read_text(encoding="utf-8"))
    scenario = load_scenarios(scenarios_dir)[events["scenario"]]
    turns = score_turns(events)
    agents = agent_turns(call_dir, transcribe=transcribe)
    caller = events["caller_turns"]
    unverified = _unverified(manifest)

    # ---- entities: look in the agent's replies after the turn, up to the second next caller turn
    respond_starts = [t["start"] for t in caller if t["kind"] == "respond" and t.get("part") != "resumed"]
    entities = []
    for t in caller:
        if t.get("part") == "resumed":      # the second half of a turn the caller was cut off in
            continue
        for key in t.get("entities", {}):
            if key not in scenario.entities:
                continue
            ent = scenario.entities[key]
            later = [s for s in respond_starts if s > t["start"]]
            until = later[1] if len(later) > 1 else 1e9
            window = [a for a in agents if t["start"] < a["start"] < until and a["text"]]
            verdicts = [(readback(ent.type, ent.value, a["text"]), a) for a in window]
            status = next((v for v, _ in verdicts if v == "correct"), None) or \
                next((v for v, _ in verdicts if v == "wrong"), None) or "absent"
            where = next((a for v, a in verdicts if v == status), None)
            key_id = f"{scenario.id}/{t['beat']}/s{events['seed']}"
            entities.append({
                "entity": key, "type": ent.type, "truth": ent.value, "beat": t["beat"],
                "expected": key in t.get("expect", "") or key in _expect_entities(scenario, t["beat"]),
                "status": "excluded" if key_id in unverified else status,
                "agent_said": where["text"] if where else "",
                "span": [t["start"], (where["end"] if where else t["end"])],
            })
    expected = [e for e in entities if e["expected"] and e["status"] != "excluded"]
    read = [e for e in expected if e["status"] != "absent"]
    ent_summary = {
        "entities_expected": len(expected),
        "readback_rate": round(len(read) / len(expected), 3) if expected else None,
        "readback_accuracy": round(sum(e["status"] == "correct" for e in read) / len(read), 3) if read else None,
        "entity_success": round(sum(e["status"] == "correct" for e in expected) / len(expected), 3) if expected else None,
        "excluded_unclear_caller": sum(e["status"] == "excluded" for e in entities),
    }

    # ---- task success
    task = None
    if judge is not None:
        try:
            task = judge(scenario, caller, agents)
        except Exception as exc:     # the judge is optional; never lose the rest of the score
            task = {"error": str(exc)}
        if task and "task_success" in task:
            # A call where the agent got a number wrong, or never confirmed one, has not done its job, whatever
            # the judge thinks (small judge models are lenient about details they can't verify).
            entity_ok = all(e["status"] == "correct" for e in expected)
            task["judge_success"] = task["task_success"]
            task["entities_ok"] = entity_ok
            task["task_success"] = bool(task["task_success"] and entity_ok)

    # ---- failures, each with the moment to play
    failures = []
    for c in turns["false_cutoffs"]:
        failures.append({"kind": "false cut-off", "span": [c["pause"][0], c["agent_started"] + 1.0],
                         "detail": f"Agent started talking {c['agent_started'] - c['pause'][0]:.1f} s into the caller's pause ({c['beat']})."})
    for c in turns["talk_overs"]:
        if not any(f["kind"] == "false cut-off" and c["beat"] in f["detail"] for f in failures):
            failures.append({"kind": "talked over caller", "span": [c["agent_started"] - 1.0, c["agent_started"] + 1.5],
                             "detail": f"Agent started talking while the caller was still speaking ({c['beat']})."})
    bc_turns = {t["beat"]: t for t in caller if t["kind"] == "backchannel"}
    for b in turns["backchannel_stops"]:
        st = bc_turns[b["beat"]]["start"]
        failures.append({"kind": "stopped on backchannel", "span": [st - 1.5, st + b["stopped_after_s"] + 1.0],
                         "detail": f"Caller said \"{bc_turns[b['beat']]['text']}\" and the agent stopped after {b['stopped_after_s']:.2f} s."})
    bi_turns = {t["beat"]: t for t in caller if t["kind"] == "barge_in"}
    for b in turns["barge_ins"]:
        if not b["ok"]:
            st = bi_turns[b["beat"]]["start"]
            took = b["yield_s"]
            failures.append({"kind": "ignored barge-in", "span": [st - 1.0, st + min(took or 4.0, 6.0) + 0.5],
                             "detail": f"Caller interrupted; agent kept talking for {took:.1f} s." if took else
                                       "Caller interrupted; agent never stopped."})
    for c in turns["self_interruptions"]:
        failures.append({"kind": "self-interruption", "span": [c - 2.0, c + 1.0],
                         "detail": "Agent cut itself off with no caller speech nearby (likely its own echo)."})
    for i, lat in enumerate(turns["latencies"]):
        if lat > SLOW_S:
            failures.append({"kind": "slow reply", "span": None, "detail": f"Agent took {lat:.1f} s to reply."})
    for e in expected:
        if e["status"] in ("wrong", "absent"):
            failures.append({"kind": "wrong entity" if e["status"] == "wrong" else "entity not confirmed",
                             "span": e["span"],
                             "detail": (f"{e['entity']} is {e['truth']}; agent said: \"{e['agent_said']}\"" if e["status"] == "wrong"
                                        else f"Agent never read back {e['entity']} ({e['truth']}).")})
    for s in events.get("skipped", []):
        if "did not reply" in s["why"]:
            failures.append({"kind": "no reply", "span": [s["at"] - 10, s["at"]], "detail": f"Agent did not reply before {s['beat']}."})
    for f in failures:
        if f["span"]:
            f["span"] = [round(max(0.0, f["span"][0]), 2), round(min(events["duration_s"], f["span"][1]), 2)]

    score = {"scenario": scenario.id, "title": scenario.title, "seed": events["seed"],
             "phone_line": meta["phone_line"]["name"], "connector": meta.get("connector"),
             "caller_voice": meta.get("caller_voice"), "duration_s": events["duration_s"],
             "turn_taking": turns["summary"], "entities": ent_summary, "entity_details": entities,
             "task": task, "failures": sorted(failures, key=lambda f: (f["span"] or [1e9])[0]),
             "agent_turns": agents, "caller_turns": caller}
    (call_dir / "score.json").write_text(json.dumps(score, ensure_ascii=False, indent=2), encoding="utf-8")
    return score


def _expect_entities(scenario, beat_id: str) -> list[str]:
    for b in scenario.beats:
        if b.id == beat_id:
            return b.expect_entity
    return []
