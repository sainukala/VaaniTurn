import asyncio
import json

import numpy as np
import pytest
import soundfile as sf

from vaaniturn.call import CallRunner, LoopbackAgent, LoopbackConnector, WebSocketConnector
from vaaniturn.caller import Caller, Scenario, SilentTTS, load_scenarios
from vaaniturn.phoneline import get_preset
from vaaniturn.scoring import score_turns

SCENARIOS = "scenarios"


def run(sid, habits, preset="clean_8k", tmp=None, seed=0):
    sc = load_scenarios(SCENARIOS)[sid]
    caller = Caller(sc, SilentTTS(), seed=seed)
    rec = asyncio.run(CallRunner(caller, LoopbackConnector(LoopbackAgent(habits)), get_preset(preset), seed=seed).run(tmp))
    return rec, score_turns(rec.to_json())["summary"]


def test_runner_writes_stereo_call_and_events(tmp_path):
    rec, _ = run("emi_reminder", "careful", tmp=tmp_path)
    x, sr = sf.read(tmp_path / "call.wav")
    assert sr == 8000 and x.shape[1] == 2 and abs(len(x) / sr - rec.duration_s) < 0.1
    ev = json.loads((tmp_path / "events.json").read_text())
    assert [t["beat"] for t in ev["caller_turns"] if t["kind"] == "respond"][0] == "greet"
    assert ev["agent_segments"] and rec.ended_by == "script finished"
    starts = [t["start"] for t in ev["caller_turns"]]
    assert starts == sorted(starts)


def test_careful_agent_passes_turn_taking(tmp_path):
    _, s = run("emi_reminder", "careful", tmp=tmp_path)
    assert s["false_cutoff_rate"] == 0 and s["talk_overs"] == 0
    assert s["backchannel_stop_rate"] == 0 and s["barge_in_success_rate"] == 1
    assert 1.5 < s["latency_p50_s"] < 2.1          # 1.2 s endpointing + 0.7 s thinking


def test_naive_agent_cuts_in_and_stops_on_backchannel(tmp_path):
    _, s = run("emi_reminder", "naive", tmp=tmp_path)
    assert s["false_cutoff_rate"] == 1
    assert s["latency_p50_s"] < 1.0


def test_polite_caller_stops_when_cut_off_and_finishes_later(tmp_path):
    sc = load_scenarios(SCENARIOS)["emi_reminder"]
    caller = Caller(sc, SilentTTS(), seed=0)
    rec = asyncio.run(CallRunner(caller, LoopbackConnector(LoopbackAgent("naive")), get_preset("clean_8k"),
                                 polite=True).run(tmp_path))
    parts = [t for t in rec.caller_turns if t.beat == "give_phone"]
    assert parts[0].part == "interrupted" and parts[-1].part == "resumed"
    s = score_turns(rec.to_json())["summary"]
    assert s["false_cutoff_rate"] == 1 and s["talk_overs"] == 0


def test_stubborn_agent_ignores_barge_in(tmp_path):
    _, s = run("emi_reminder", "stubborn", tmp=tmp_path)
    assert s["barge_in_success_rate"] == 0


def test_speakerphone_echo_makes_agents_interrupt_themselves(tmp_path):
    _, s = run("emi_reminder", "careful", preset="speakerphone_home", tmp=tmp_path)
    assert s["self_interruptions"] >= 1


def test_websocket_twilio_connector_against_local_agent(tmp_path):
    from vaaniturn.call.testserver import serve

    sc = Scenario.from_dict({
        "id": "ws_smoke", "title": "t", "domain": "test", "agent_task": "a", "caller_goal": "g", "success": ["s"],
        "entities": [{"key": "pin", "type": "pincode", "value": "560034"}],
        "beats": [{"id": "hello", "say": "हेलो जी"}, {"id": "pin", "say": "पिनकोड <pause=1.0> {pin}", "expect": "wait_for_me"}]})

    async def main():
        ready, stop = asyncio.Event(), asyncio.Event()
        server = asyncio.create_task(serve(8799, "careful", ready=ready, stop=stop))
        await ready.wait()
        caller = Caller(sc, SilentTTS(), seed=0)
        runner = CallRunner(caller, WebSocketConnector("ws://127.0.0.1:8799", "twilio"), get_preset("clean_8k"),
                            first_wait_s=1.0, tail_s=3.0, max_call_s=40)
        rec = await runner.run(tmp_path)
        stop.set()
        await server
        return rec

    rec = asyncio.run(main())
    s = score_turns(rec.to_json())["summary"]
    assert len(rec.caller_turns) == 2 and rec.agent_segments
    assert s["false_cutoff_rate"] == 0
    assert 1.3 < s["latency_p50_s"] < 2.6     # careful agent's 1.9 s, plus network and buffering slack
