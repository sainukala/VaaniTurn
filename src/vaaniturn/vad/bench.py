"""Benchmark end-of-turn detectors on the synthetic caller over simulated phone lines.

For every caller turn in the scenarios, the turn is placed in a stream with 1.5 s
of line noise before it and 3 s after, degraded with a phone-line preset, and
played 20 ms at a time to each detector. Because the caller is synthetic, the
truth is exact: when speech starts, where each deliberate pause is, when the
turn really ends.

Metrics, per detector and phone line:
- premature end-of-turn: the detector said "done" before the caller finished
  (this is what makes a bot cut in during "mera pincode hai... ek second")
- end-of-turn delay: time from the real end to the detector's "done" (p50, p95)
- missed end: no "done" within 3 s
- false start: "speech started" during the noise before the caller spoke

    .venv-agent/bin/python -m vaaniturn.vad.bench runs/vad_bench --preset clean_8k --preset mobile_typical
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .. import audio
from ..caller import Caller, MacSayTTS, load_scenarios
from ..phoneline import degrade, get_preset
from .endpointers import FRAME, SR, EnergyEndpointer, SileroEndpointer, SmartTurnEndpointer

LEAD_S, TAIL_S = 1.5, 3.0


def build_items(scenarios_dir: str, seeds: int, tts) -> list[dict]:
    items = []
    for sc in load_scenarios(scenarios_dir).values():
        for seed in range(seeds):
            caller = Caller(sc, tts, seed=seed)
            for ex in caller.exchanges():
                t = ex.respond
                items.append({"scenario": sc.id, "beat": t.beat_id, "seed": seed, "audio16": t.audio,
                              "dur": t.duration_s, "pauses": t.pauses, "expect": t.expect})
    return items


def run_detector(det, x: np.ndarray) -> tuple[list[float], list[float]]:
    det.reset()
    starts, ends = [], []
    for i in range(0, len(x) - FRAME + 1, FRAME):
        s, e = det.step(x[i:i + FRAME])
        t = (i + FRAME) / SR
        if s:
            starts.append(t)
        if e:
            ends.append(t)
    return starts, ends


def evaluate(items, presets, detectors, seed=0):
    rows = []
    for preset in presets:
        cfg = get_preset(preset)
        for k, it in enumerate(items):
            lead = np.zeros(int(LEAD_S * 16000), np.float32)
            tail = np.zeros(int(TAIL_S * 16000), np.float32)
            stream = np.concatenate([lead, it["audio16"], tail])
            x = degrade(stream, 16000, cfg, seed=seed * 10007 + k).audio
            true_start, true_end = LEAD_S, LEAD_S + it["dur"]
            pauses = [(LEAD_S + a, LEAD_S + b) for a, b in it["pauses"]]
            for det in detectors:
                starts, ends = run_detector(det, x)
                premature = [e for e in ends if true_start < e < true_end - 0.05]
                in_pause = [e for e in premature if any(a <= e <= b + 0.3 for a, b in pauses)]
                after = [e for e in ends if e >= true_end - 0.05]
                rows.append({
                    "preset": preset, "detector": det.name, "scenario": it["scenario"], "beat": it["beat"],
                    "seed": it["seed"], "has_pause": int(bool(pauses)),
                    "false_start": int(any(s < true_start - 0.1 for s in starts)),
                    "premature": int(bool(premature)), "premature_in_pause": int(bool(in_pause)),
                    "eot_delay": round(after[0] - true_end, 3) if after else "",
                    "missed_end": int(not after),
                })
    return rows


def summarize(rows) -> list[dict]:
    out = []
    keys = sorted({(r["preset"], r["detector"]) for r in rows}, key=lambda k: (k[0], k[1]))
    for preset, det in keys:
        sel = [r for r in rows if r["preset"] == preset and r["detector"] == det]
        paused = [r for r in sel if r["has_pause"]]
        delays = [r["eot_delay"] for r in sel if r["eot_delay"] != ""]
        out.append({
            "preset": preset, "detector": det, "turns": len(sel),
            "premature_eot_%": round(100 * np.mean([r["premature"] for r in sel]), 1),
            "cut_in_pause_%": round(100 * np.mean([r["premature_in_pause"] for r in paused]), 1) if paused else "",
            "eot_delay_p50_s": round(float(np.percentile(delays, 50)), 2) if delays else "",
            "eot_delay_p95_s": round(float(np.percentile(delays, 95)), 2) if delays else "",
            "missed_end_%": round(100 * np.mean([r["missed_end"] for r in sel]), 1),
            "false_start_%": round(100 * np.mean([r["false_start"] for r in sel]), 1),
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--preset", action="append")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--scenarios", default="scenarios")
    p.add_argument("--endpoint-s", type=float, default=0.8, help="silence timeout for the energy and Silero detectors")
    args = p.parse_args()
    presets = args.preset or ["clean_8k", "mobile_typical", "street_traffic", "weak_signal_2g"]
    tts = MacSayTTS("Lekha", cache_dir="data/tts_cache", number_voice="Tara")
    items = build_items(args.scenarios, args.seeds, tts)
    detectors = [EnergyEndpointer(args.endpoint_s), SileroEndpointer(args.endpoint_s), SmartTurnEndpointer()]
    rows = evaluate(items, presets, detectors)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "turns.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = summarize(rows)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    for s in summary:
        print(" | ".join(f"{k}={v}" for k, v in s.items()))


if __name__ == "__main__":
    main()
