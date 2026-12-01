"""Plot one clip under every condition in a degrade-dataset output folder.

    python scripts/compare_spectrograms.py runs/demo pincode runs/demo/pincode.png
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import spectrogram

from vaaniturn import audio

root, clip_id, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
conds = sorted(p for p in root.iterdir() if (p / "audios" / f"{clip_id}.wav").exists())
conds.sort(key=lambda p: (p.name != "reference_16k", p.name))
fig, axes = plt.subplots(len(conds), 1, figsize=(10, 1.6 * len(conds)), sharex=True)
for ax, cond in zip(np.atleast_1d(axes), conds):
    x, sr = audio.load(cond / "audios" / f"{clip_id}.wav")
    f, t, s = spectrogram(x, sr, nperseg=int(0.025 * sr), noverlap=int(0.015 * sr))
    ax.pcolormesh(t, f / 1000, 10 * np.log10(s + 1e-10), shading="auto", vmin=-110, vmax=-30, cmap="magma")
    ax.set_ylim(0, 8)
    ax.set_ylabel("kHz")
    ax.set_title(cond.name, fontsize=9, loc="left")
axes[-1].set_xlabel("seconds")
fig.tight_layout()
fig.savefig(out, dpi=110)
print(f"wrote {out}")
