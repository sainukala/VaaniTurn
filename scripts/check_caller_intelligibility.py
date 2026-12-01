"""Can a good listener recover the caller's entities from the caller's own audio?

Renders every scenario's entity-carrying lines with the caller voice, optionally
through a phone line, transcribes them with local Whisper and compares the
numbers heard with the ground truth. If this fails on a clean line, the voice is
the problem and the benchmark would blame the agent for it.

    python scripts/check_caller_intelligibility.py runs/intelligibility --preset clean_8k --preset mobile_typical
"""

import argparse
import csv
from pathlib import Path

from vaaniturn import audio
from vaaniturn.caller import Caller, MacSayTTS, ParlerTTS, load_scenarios
from vaaniturn.scoring.entities import digit_string, judge, numbers_in  # noqa: F401
from vaaniturn.phoneline import get_preset

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--preset", action="append", help="repeatable; default clean_8k")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--voice", default="Lekha")
    p.add_argument("--number-voice", default=None)
    p.add_argument("--engine", choices=["say", "parler"], default="say")
    p.add_argument("--model", default="large-v3-turbo")
    p.add_argument("--scenarios", default="scenarios")
    p.add_argument("--rescore", action="store_true", help="re-score an existing intelligibility.csv without re-running")
    args = p.parse_args()
    args.preset = args.preset or ["clean_8k"]
    if args.rescore:
        return rescore(Path(args.output) / "intelligibility.csv")

    from faster_whisper import WhisperModel

    model = WhisperModel(args.model, device="auto", compute_type="int8")
    tts = (ParlerTTS("Divya" if args.voice == "Lekha" else args.voice, cache_dir="data/tts_cache") if args.engine == "parler"
           else MacSayTTS(args.voice, cache_dir="data/tts_cache", number_voice=args.number_voice))
    out = Path(args.output)
    rows = []
    for sc in load_scenarios(args.scenarios).values():
        for seed in range(args.seeds):
            caller = Caller(sc, tts, seed=seed)
            for ex in caller.exchanges():
                for turn in [ex.respond] + ex.interjections:
                    if not turn.entities:
                        continue
                    for preset in args.preset:
                        x = turn.through_phone(get_preset(preset), seed=seed) if preset != "reference_16k" else turn.audio
                        sr = 8000 if preset != "reference_16k" else 16000
                        path = out / preset / f"{sc.id}_{turn.beat_id}_s{seed}.wav"
                        audio.save(path, x, sr)
                        segs, _ = model.transcribe(str(path), language="hi", beam_size=5, condition_on_previous_text=False)
                        heard = " ".join(s.text.strip() for s in segs)
                        for key, value in turn.entities.items():
                            ent = sc.entities[key]
                            ok = judge(ent.type, value, heard)
                            rows.append({"preset": preset, "scenario": sc.id, "beat": turn.beat_id, "seed": seed,
                                         "entity": key, "type": ent.type, "truth": value, "ok": int(ok), "heard": heard})
                            print(f"{'OK ' if ok else 'BAD'} {preset:14s} {sc.id:20s} {key:8s} {value:12s} <- {heard[:90]}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "intelligibility.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print()
    for preset in args.preset:
        for typ in sorted({r["type"] for r in rows}):
            sel = [r for r in rows if r["preset"] == preset and r["type"] == typ]
            print(f"{preset:14s} {typ:14s} {sum(r['ok'] for r in sel)}/{len(sel)}")


def rescore(path: Path) -> None:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["ok"] = int(judge(r["type"], r["truth"], r["heard"]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)


def summarize(rows: list[dict]) -> None:
    digit_types = {"pincode", "phone", "otp", "account_last4"}
    for preset in dict.fromkeys(r["preset"] for r in rows):
        sel = [r for r in rows if r["preset"] == preset]
        d = [int(r["ok"]) for r in sel if r["type"] in digit_types]
        a = [int(r["ok"]) for r in sel if r["type"] == "amount_inr"]
        n = [int(r["ok"]) for r in sel if r["type"] == "name"]
        print(f"{preset:14s} digits {sum(d)}/{len(d)}  amounts {sum(a)}/{len(a)}  names {sum(n)}/{len(n)}")


if __name__ == "__main__":
    main()
