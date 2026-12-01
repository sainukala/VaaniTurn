import asyncio
import json

from vaaniturn.call import CallRunner, LoopbackAgent, LoopbackConnector
from vaaniturn.caller import Caller, SilentTTS, load_scenarios
from vaaniturn.phoneline import get_preset
from vaaniturn.report import call_report, run_report
from vaaniturn.scoring.call_score import score_call
from vaaniturn.scoring.entities import readback
from vaaniturn.scoring.judge import parse


def test_readback_digits_amounts_names():
    assert readback("phone", "9845621073", "आपका नंबर 98456 21073 है") == "correct"
    assert readback("phone", "9845621073", "नौ आठ चार पाँच छह दो एक शून्य सात तीन") == "correct"
    assert readback("phone", "9845621073", "आपका नंबर 9845621037 है") == "wrong"
    assert readback("pincode", "560034", "ठीक है, नोट कर लिया") == "absent"
    assert readback("amount_inr", "15300", "आपकी EMI 15,300 रुपये है") == "correct"
    assert readback("amount_inr", "15300", "पंद्रह हज़ार रुपये") == "wrong"
    assert readback("name", "रेखा कुमारी", "धन्यवाद रेखा कुमारी जी") == "correct"


def test_judge_parse_is_robust():
    sc = load_scenarios("scenarios")["emi_reminder"]
    ok = parse('```json\n{"criteria":[{"met":true,"reason":"a"},{"met":true,"reason":"b"},{"met":true,"reason":"c"}]}\n```', sc)
    assert ok["task_success"] and ok["parsed"]
    bad = parse("I think it went fine", sc)
    assert not bad["task_success"] and not bad["parsed"]


def test_score_and_reports_from_a_loopback_call(tmp_path):
    sc = load_scenarios("scenarios")["emi_reminder"]
    d = tmp_path / "calls" / "emi"
    asyncio.run(CallRunner(Caller(sc, SilentTTS(), seed=0), LoopbackConnector(LoopbackAgent("naive")),
                           get_preset("clean_8k")).run(d))
    s = score_call(d, transcribe=False)
    kinds = {f["kind"] for f in s["failures"]}
    assert "false cut-off" in kinds
    assert all(f["span"] is None or f["span"][0] <= f["span"][1] for f in s["failures"])
    assert s["entities"]["entities_expected"] >= 3          # the loopback agent never reads anything back
    assert s["entities"]["entity_success"] == 0
    page = call_report(d).read_text()
    assert "data:audio/wav;base64," in page and "false cut-off" in page
    run_report(tmp_path / "calls")
    rep = json.loads((tmp_path / "calls" / "report.json").read_text())
    assert rep["overall"]["calls"] == 1 and rep["overall"]["false_cutoff_rate"] == 1.0
