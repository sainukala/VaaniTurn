"""Measure how much each phone-line condition hurts speech recognition.

Runs a free local ASR model (Whisper via faster-whisper) over every condition
folder written by `vaaniturn sweep` or `vaaniturn degrade-dataset`, and reports
word and character error rate per condition. A believable simulator should
show WER climbing steadily as conditions get worse; a flat line or a cliff
means a stage is too weak or too strong.

    pip install -e '.[wer]'
    python scripts/wer_drop.py runs/fleurs_presets --model large-v3-turbo

Writes, per condition, `<condition>/asr_<model>/results.csv` with the same
id, gt, pred, wer columns Calibrate uses, then a `wer_summary.csv` and
`wer_summary.png` at the top.

Hindi caveat: references spell numbers as words ("पाँच सौ") and the model may
write digits ("500"), which counts as an error here. Entity-aware scoring, which
treats both as the same number, comes with the week 4 scorer.
"""

import argparse
import csv
import re
import time
import unicodedata
from pathlib import Path

from vaaniturn.dataset import read_dataset

PUNCT = re.compile(r"[।॥.,!?;:\"'()\[\]{}\-–—…]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = PUNCT.sub(" ", text)
    return " ".join(text.split())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("root", help="folder of condition folders, each with stt.csv + audios/")
    p.add_argument("--model", default="large-v3-turbo")
    p.add_argument("--language", default="hi")
    p.add_argument("--device", default="auto")
    p.add_argument("--compute-type", default="int8")
    p.add_argument("--limit", type=int, default=0, help="clips per condition (0 = all)")
    p.add_argument("--resume", action="store_true",
                   help="reuse a condition's existing results.csv when it covers every clip")
    args = p.parse_args()

    import jiwer
    from faster_whisper import WhisperModel

    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
    root = Path(args.root)
    conditions = sorted(d for d in root.iterdir() if (d / "stt.csv").exists())
    summary = []
    for cond in conditions:
        clips = read_dataset(cond)
        if args.limit:
            clips = clips[: args.limit]
        out = cond / f"asr_{args.model}"
        done = out / "results.csv"
        if args.resume and done.exists():
            with open(done, newline="", encoding="utf-8") as f:
                old = list(csv.DictReader(f))
            if [r["id"] for r in old] == [c.id for c in clips]:
                refs = [normalize(r["gt"]) for r in old]
                hyps = [normalize(r["pred"]) for r in old]
                wer, cer = jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)
                summary.append({"condition": cond.name, "clips": len(clips), "wer": round(wer, 4),
                                "cer": round(cer, 4), "seconds": ""})
                print(f"{cond.name:40s} WER {wer:6.1%}  CER {cer:6.1%}  ({len(clips)} clips, reused)", flush=True)
                continue
        refs, hyps, rows = [], [], []
        start = time.time()
        for clip in clips:
            segments, _ = model.transcribe(str(clip.path), language=args.language, beam_size=5,
                                           vad_filter=False, condition_on_previous_text=False)
            pred = " ".join(s.text.strip() for s in segments)
            ref_n, hyp_n = normalize(clip.text), normalize(pred)
            refs.append(ref_n)
            hyps.append(hyp_n)
            rows.append({"id": clip.id, "gt": clip.text, "pred": pred,
                         "wer": round(jiwer.wer(ref_n, hyp_n), 4) if ref_n else "",
                         "cer": round(jiwer.cer(ref_n, hyp_n), 4) if ref_n else ""})
        out.mkdir(exist_ok=True)
        with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["id", "gt", "pred", "wer", "cer"])
            w.writeheader()
            w.writerows(rows)
        wer, cer = jiwer.wer(refs, hyps), jiwer.cer(refs, hyps)
        summary.append({"condition": cond.name, "clips": len(clips), "wer": round(wer, 4), "cer": round(cer, 4),
                        "seconds": round(time.time() - start, 1)})
        print(f"{cond.name:40s} WER {wer:6.1%}  CER {cer:6.1%}  ({len(clips)} clips)", flush=True)

    with open(root / "wer_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    _plot(summary, root / "wer_summary.png", args.model)


def _plot(summary: list[dict], path: Path, model: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    rows = sorted(summary, key=lambda r: r["wer"])
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(rows) + 1.2))
    ax.barh([r["condition"] for r in rows], [100 * r["wer"] for r in rows], color="#4a6fa5")
    for i, r in enumerate(rows):
        ax.text(100 * r["wer"] + 0.5, i, f"{100 * r['wer']:.1f}%", va="center", fontsize=8)
    ax.set_xlabel(f"Word error rate, % ({model}, Hindi)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


if __name__ == "__main__":
    main()
