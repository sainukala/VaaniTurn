"""Download Hindi test clips from Google's FLEURS and save them in Calibrate's layout.

FLEURS (CC-BY-4.0) has read speech from many Hindi speakers recorded on ordinary
microphones, with clean transcripts: a fair "before" for measuring how much
each phone-line condition hurts recognition.

    pip install -e '.[wer]'
    python scripts/fetch_fleurs_hi.py data/fleurs_hi --limit 200

Needs network access to huggingface.co. The Hindi test split is a few hundred MB.
"""

import argparse
import csv
import io
from pathlib import Path

import soundfile as sf

from vaaniturn import audio


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("output")
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--split", default="test")
    args = p.parse_args()

    from datasets import Audio, load_dataset

    ds = load_dataset("google/fleurs", "hi_in", split=args.split, streaming=True)
    # decode=False: read the raw bytes and decode with soundfile, which avoids
    # pulling in torch/torchcodec just to read WAVs
    ds = ds.cast_column("audio", Audio(decode=False))
    out = Path(args.output)
    (out / "audios").mkdir(parents=True, exist_ok=True)
    with open(out / "stt.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "text"])
        for i, row in enumerate(ds):
            if i >= args.limit:
                break
            cid = f"fleurs_hi_{row['id']}_{i}"
            x, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32", always_2d=True)
            audio.save(out / "audios" / f"{cid}.wav", audio.resample(x.mean(axis=1), sr, 16000), 16000)
            w.writerow([cid, row["transcription"]])
    print(f"wrote {min(i + 1, args.limit)} clips to {out}")


if __name__ == "__main__":
    main()
