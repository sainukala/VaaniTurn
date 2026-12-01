import random
from pathlib import Path

import numpy as np
import pytest

from vaaniturn import audio
from vaaniturn.caller import Caller, ClaudeBrain, ScriptedBrain, SilentTTS, load_scenarios
from vaaniturn.caller.numbers import english_words, hindi_words, speak_digits
from vaaniturn.caller.scenario import Scenario, expand_line
from vaaniturn.caller.session import run_text_call
from vaaniturn.phoneline import get_preset

SCENARIOS = Path(__file__).parent.parent / "scenarios"


def test_hindi_number_words():
    assert hindi_words(15300) == "पंद्रह हज़ार तीन सौ"
    assert hindi_words(2499) == "दो हज़ार चार सौ निन्यानवे"
    assert hindi_words(125000) == "एक लाख पच्चीस हज़ार"
    assert hindi_words(0) == "शून्य"
    assert english_words(12750) == "twelve thousand seven hundred fifty"


def test_digits_and_groups_and_double():
    assert speak_digits("560034", "hi") == "पाँच छह शून्य शून्य तीन चार"
    assert speak_digits("9988", "en") == "double nine double eight"
    assert speak_digits("123456", "hi", group=3, group_pause=1.0).count("<pause=1.00>") == 1


def test_all_ten_scenarios_load_and_cover_behaviours():
    scs = load_scenarios(SCENARIOS)
    assert len(scs) == 10
    kinds = [b.kind for s in scs.values() for b in s.beats]
    assert kinds.count("backchannel") >= 5 and kinds.count("barge_in") >= 5
    assert sum(any("<pause=" in l for l in b.say) or any(":" in l and "{" in l for l in b.say)
               for s in scs.values() for b in s.beats if b.expect == "wait_for_me") >= 5
    for s in scs.values():
        assert s.entities and any(b.expect_entity for b in s.beats)
        assert {e.type for e in s.entities.values()} <= {"pincode", "phone", "amount_inr", "name", "date", "account_last4", "otp"}


def test_validation_rejects_bad_scenarios():
    base = {"id": "x", "title": "t", "domain": "d", "agent_task": "a", "caller_goal": "g", "success": ["s"],
            "entities": [{"key": "p", "type": "pincode", "value": "12345"}], "beats": [{"id": "a", "say": "hi"}]}
    with pytest.raises(ValueError, match="6 digits"):
        Scenario.from_dict(base)
    base["entities"][0]["value"] = "123456"
    base["beats"][0]["say"] = "{nope}"
    with pytest.raises(ValueError, match="not an entity"):
        Scenario.from_dict(base)


def test_expand_line_puts_pauses_between_speech():
    sc = load_scenarios(SCENARIOS)["kyc_address"]
    segs = expand_line("पिनकोड है... <pause=1.6> {pincode:hi}", sc, random.Random(0))
    assert [s.kind for s in segs] == ["speech", "pause", "speech"]
    assert segs[1].seconds == 1.6 and "पाँच छह शून्य शून्य तीन चार" in segs[2].text


def test_caller_is_deterministic_per_seed_and_records_ground_truth():
    sc = load_scenarios(SCENARIOS)["kyc_address"]
    runs = []
    for seed in (1, 1, 2):
        c = Caller(sc, SilentTTS(), seed=seed)
        runs.append([(t.text, t.start_s) for ex in c.exchanges() for t in [ex.respond] + ex.interjections])
    assert runs[0] == runs[1]
    c = Caller(sc, SilentTTS(), seed=0)
    turns = [t for ex in c.exchanges() for t in [ex.respond] + ex.interjections]
    pin = next(t for t in turns if t.beat_id == "pincode_with_hesitation")
    assert pin.entities == {"pincode": "560034"} and pin.expect == "wait_for_me"
    assert len(pin.pauses) >= 1
    (a, b), = pin.pauses[:1]
    assert 1.4 < b - a < 1.7 and b <= pin.duration_s
    assert np.abs(pin.audio[int(a * 16000) + 100:int(b * 16000) - 100]).max() == 0   # the pause is real silence
    bc = next(t for t in turns if t.kind == "backchannel")
    assert bc.expect == "keep_talking"


def test_full_call_against_mock_agent_writes_timeline_and_8k_audio(tmp_path):
    sc = load_scenarios(SCENARIOS)["emi_reminder"]
    caller = Caller(sc, SilentTTS(), seed=0)
    replies = iter(["नमस्ते, आपकी EMI बाकी है।"] * 20)
    events = run_text_call(caller, lambda h: next(replies), get_preset("mobile_typical"), tmp_path)
    who = [e.who for e in events]
    assert who.count("agent") == len([b for b in sc.beats if b.kind == "respond"])
    assert any(e.kind == "barge_in" for e in events) and any(e.kind == "backchannel" for e in events)
    assert all(events[i].t_start <= events[i + 1].t_start or events[i].kind != "respond" for i in range(len(events) - 1))
    wavs = sorted(tmp_path.glob("*.wav"))
    assert len(wavs) == len([e for e in events if e.who == "caller"])
    assert audio.load(wavs[0])[1] == 8000
    assert (tmp_path / "timeline.json").exists()


class FakeClient:
    def __init__(self, reply):
        self.reply = reply
        self.messages = self

    def create(self, **kw):
        class B:
            type = "text"
            text = self.reply
        class M:
            content = [B]
        return M


def test_claude_brain_cannot_change_entities_or_pauses():
    sc = load_scenarios(SCENARIOS)["kyc_address"]
    beat = next(b for b in sc.beats if b.id == "pincode_with_hesitation")
    good = ClaudeBrain(client=FakeClient("अरे पिनकोड... <pause=1.6> एक second, <pause=0.6> {pincode:hi} है।"))
    line = good.say(beat, sc, random.Random(0), [])
    assert "{pincode:hi}" in line or "{pincode:mixed:3:0.7}" in line
    bad = ClaudeBrain(client=FakeClient("पिनकोड पाँच छह शून्य शून्य तीन पाँच है।"))   # spells a (wrong) pincode itself
    assert "{pincode" in bad.say(beat, sc, random.Random(0), [])
    assert bad.rejected == 1


def test_number_segments_are_tagged_and_markers_never_leak():
    sc = load_scenarios(SCENARIOS)["emi_reminder"]
    segs = expand_line("number {phone:hi:4:1.0} और amount {amount:hi}", sc, random.Random(0))
    assert all("⦇" not in s.text and "⦈" not in s.text for s in segs)
    assert [s.hint for s in segs if s.kind == "speech"] == ["", "digits", "digits", "digits", "", "amount"]
    assert [s.kind for s in segs].count("pause") == 2


def test_verify_retries_failed_takes_and_records_them(tmp_path):
    from vaaniturn.caller.verify import verify

    class FakeVerifier:
        """Hears the right digits only from the second take onward."""
        def __init__(self):
            self.calls = 0
        def heard(self, x, sr):
            self.calls += 1
            return "पाँच छह शून्य शून्य तीन चार" if self.calls % 2 == 0 else "कुछ और"

    one = tmp_path / "sc"
    one.mkdir()
    (one / "a.yaml").write_text(
        "id: a\ntitle: t\ndomain: d\nagent_task: x\ncaller_goal: g\nsuccess: [s]\n"
        "entities: [{key: pin, type: pincode, value: '560034'}]\n"
        "beats:\n  - {id: hi, say: 'हेलो'}\n  - {id: pin, say: 'पिनकोड {pin:hi}'}\n", encoding="utf-8")
    data = verify(tmp_path / "m.json", SilentTTS(), str(one), seeds=1, max_takes=3, verifier=FakeVerifier())
    rep = data["report"]["silent-test"]["a/pin/s0"]
    assert rep["ok"] and rep["takes_tried"] == 2
    assert data["takes"]["silent-test"]["पाँच छह शून्य शून्य तीन चार"] == 1
