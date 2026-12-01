"""Join one clip's versions (reference first, then each condition) into one WAV to listen to.

    python scripts/make_listening_reel.py runs/demo pincode runs/demo/listen_pincode.wav
Prints the start time of each condition so you know what you are hearing.
"""

import sys
from pathlib import Path

import numpy as np

from vaaniturn import audio

root, clip_id, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
conds = sorted(p for p in root.iterdir() if (p / "audios" / f"{clip_id}.wav").exists())
conds.sort(key=lambda p: (p.name != "reference_16k", p.name))
gap = np.zeros(int(0.7 * 8000), np.float32)
parts, t = [], 0.0
for cond in conds:
    x, _ = audio.load(cond / "audios" / f"{clip_id}.wav", 8000)
    print(f"{t:6.1f}s  {cond.name}")
    parts += [x, gap]
    t += (len(x) + len(gap)) / 8000
audio.save(out, np.concatenate(parts), 8000)
print(f"wrote {out}")
