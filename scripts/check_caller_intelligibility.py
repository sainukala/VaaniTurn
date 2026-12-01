"""Can a good listener recover the caller's entities from the caller's own audio?

Renders every scenario's entity-carrying lines with the caller voice, optionally
through a phone line, transcribes them with local Whisper and compares the
numbers heard with the ground truth. If this fails on a clean line, the voice is
the problem and the benchmark would blame the agent for it.

    python scripts/check_caller_intelligibility.py runs/intelligibility --preset clean_8k --preset mobile_typical
"""

import argparse
import csv
import re
import unicodedata
from pathlib import Path

from vaaniturn import audio
from vaaniturn.caller import Caller, MacSayTTS, ParlerTTS, load_scenarios
from vaaniturn.caller.numbers import EN_0_19, EN_DIGITS, EN_TENS, HI_0_99
from vaaniturn.phoneline import get_preset

HI_VALUE = {w.replace("़", ""): i for i, w in enumerate(HI_0_99)} | {"पांच": 5, "छे": 6, "छः": 6, "साथ": 7, "बारे": 12}
EN_VALUE = {w: i for i, w in enumerate(EN_0_19)} | {w: 10 * i for i, w in enumerate(EN_TENS) if w != "_"}
SCALE = {"सौ": 100, "सो": 100, "हज़ार": 1000, "हजार": 1000, "लाख": 100000, "hundred": 100, "thousand": 1000, "lakh": 100000}
DIGIT_WORD = {w.replace("़", ""): str(i) for i, w in enumerate(HI_0_99[:10])} | {w: str(i) for i, w in enumerate(EN_DIGITS)}
# How Whisper actually spells spoken digits: Hindi spelling variants, and English digit words
# written in Devanagari ("टू", "फाइव"). Nukta is stripped before lookup.
DIGIT_VARIANTS = {
    "0": "शून्य शुन्य शून्या शूनिय शूनय शोन्य सुन्य जीरो जिरो जेरो जरो",
    "1": "इक वन",
    "2": "दू टू ट्रो टु",
    "3": "तीम थ्री त्री",
    "4": "फोर फॉर",
    "5": "पांच पाच फाइव फाईव फव",
    "6": "छः छे छै सिक्स",
    "7": "साथ सेवन सेवेन सिवन",
    "8": "आट आथ आत एट",
    "9": "नो नाइन नाईन",
}
for _d, _words in DIGIT_VARIANTS.items():
    DIGIT_WORD.update({w: _d for w in _words.split()})
REPEAT = {"double": 2, "डबल": 2, "दबल": 2, "दूबल": 2, "triple": 3, "ट्रिपल": 3}
DEVANAGARI_DIGITS = {ord("०") + i: str(i) for i in range(10)}


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).translate(DEVANAGARI_DIGITS).lower().replace("़", "")
    # Devanagari vowel signs are not \w, so split on spaces and punctuation instead of on \w
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"[.,!?;:\u0964\u0965\"'()\-]", " ", text)
    return re.findall(r"\d+|[^\s\d]+", text)


def digit_string(text: str) -> str:
    out, toks, i = [], tokens(text), 0
    while i < len(toks):
        t = toks[i]
        if t.isdigit():
            out.append(t)
        elif t in REPEAT and i + 1 < len(toks) and (toks[i + 1] in DIGIT_WORD or toks[i + 1].isdigit()):
            nxt = toks[i + 1]
            out.append((nxt if nxt.isdigit() else DIGIT_WORD[nxt]) * REPEAT[t])
            i += 1
        elif t in DIGIT_WORD:
            out.append(DIGIT_WORD[t])
        i += 1
    return "".join(out)


def numbers_in(text: str) -> set[int]:
    """Every number heard, as digits or as Hindi / English number words."""
    found, total, cur, seen = set(), 0, 0, False
    for t in tokens(text) + ["."]:
        if t.isdigit():
            found.add(int(t))
        elif t in HI_VALUE or t in EN_VALUE:
            cur += HI_VALUE.get(t, EN_VALUE.get(t, 0)) if t in HI_VALUE else EN_VALUE[t]
            seen = True
        elif t in SCALE and seen or t in SCALE and cur:
            if SCALE[t] == 100:
                cur = max(cur, 1) * 100
            else:
                total += max(cur, 1) * SCALE[t]
                cur = 0
            seen = True
        else:
            if seen:
                found.add(total + cur)
            total, cur, seen = 0, 0, False
    joined = "".join(re.findall(r"\d+", text.replace(",", "")))
    if joined:
        found.add(int(joined))
    return found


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


def judge(typ: str, truth: str, heard: str) -> bool:
    if typ in {"pincode", "phone", "otp", "account_last4"}:
        return truth in digit_string(heard)
    if typ == "amount_inr":
        return int(truth) in numbers_in(heard)
    return truth.replace(" ", "") in heard.replace(" ", "")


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
