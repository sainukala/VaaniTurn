"""Use recordings of a real person as the caller, instead of a synthetic voice.

Put one audio file per scenario line in a folder, named <scenario>__<beat>.<ext>
(wav, m4a, mp3 or anything ffmpeg reads), for example:

    recordings/sai/emi_reminder__give_phone.m4a

`docs/RECORDING_SCRIPT.md` lists every line to read, with file names. Lines without a
recording fall back to the synthetic voice. Mid-sentence pauses are found in the
recording itself (silences of `min_pause_s` or more between words), so the ground
truth for "did the agent wait?" comes from how the person actually paused.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .. import audio
from .scenario import PAUSE_TAG, PLACEHOLDER, Scenario

SR = 16000
EXTS = (".wav", ".m4a", ".mp3", ".aac", ".ogg", ".flac", ".caf", ".opus")


def find_recording(folder: str | Path, scenario_id: str, beat_id: str) -> Path | None:
    for ext in EXTS:
        p = Path(folder) / f"{scenario_id}__{beat_id}{ext}"
        if p.exists():
            return p
    return None


def load_recording(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        x, _ = audio.load(path, SR)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "r.wav"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(path), "-ar", str(SR), "-ac", "1", str(wav)],
                           check=True)
            x, _ = audio.load(wav, SR)
    x = _trim(x)
    peak = float(np.abs(x).max()) or 1.0
    return (x / peak * 0.7).astype(np.float32)


def _trim(x: np.ndarray, keep_s: float = 0.08) -> np.ndarray:
    level = _frame_db(x)
    loud = np.where(level > level.max() - 35)[0]
    if loud.size == 0:
        return x
    k = int(keep_s * SR)
    return x[max(0, loud[0] * 320 - k): (loud[-1] + 1) * 320 + k]


def _frame_db(x: np.ndarray, frame: int = 320) -> np.ndarray:
    n = len(x) // frame
    f = x[: n * frame].reshape(n, frame).astype(np.float64)
    return 10 * np.log10(np.mean(f**2, axis=1) + 1e-12)


def find_pauses(x: np.ndarray, min_pause_s: float = 0.5, below_peak_db: float = 30.0) -> list[tuple[float, float]]:
    """Silences of at least `min_pause_s` between speech, in seconds."""
    level = _frame_db(x)
    quiet = level < level.max() - below_peak_db
    pauses, start = [], None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * 0.02 >= min_pause_s and start > 0:
                pauses.append((round(start * 0.02, 3), round(i * 0.02, 3)))
            start = None
    return pauses


# ------------------------------------------------------------ the script --

def script_line(line: str, scenario: Scenario) -> str:
    """A line as a person should read it: numbers written out in groups, pauses marked."""

    def ent(m: re.Match) -> str:
        key, spec = m.group(1), (m.group(2) or "")
        e = scenario.entities[key]
        parts = (spec or e.spoken_default).split(":") if (spec or e.spoken_default) else []
        if e.type in {"pincode", "phone", "otp", "account_last4"}:
            group = int(parts[1]) if len(parts) > 1 and parts[1] else 0
            digits = e.value
            if group:
                chunks = [digits[i:i + group] for i in range(0, len(digits), group)]
                return " … (pause) … ".join(" ".join(c) for c in chunks)
            return " ".join(digits)
        if e.type == "amount_inr":
            return f"{int(e.value):,}"
        return e.value

    text = PLACEHOLDER.sub(ent, line)
    return PAUSE_TAG.sub(lambda m: f"… (pause about {float(m.group(1)):.0f} s) …", text)
