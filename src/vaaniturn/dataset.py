"""Read and write speech datasets in Calibrate's STT layout.

Calibrate (ARTPARK, https://calibrate.artpark.ai) benchmarks STT providers on a
folder like this:

    data/
    ├── stt.csv          # columns: id, text
    └── audios/
        ├── audio_1.wav
        └── audio_2.wav

VaaniTurn reads the same layout and writes one such folder per phone-line
condition, so any degraded set can be fed straight to
``calibrate-agent stt -i <folder>`` to compare STT vendors under that condition.
VaaniTurn adds a ``conditions.csv`` index and a ``.json`` sidecar per clip with
the exact degradation applied; Calibrate ignores both.
"""

from __future__ import annotations

import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio
from .phoneline import PhoneLineConfig, degrade


@dataclass
class Clip:
    id: str
    text: str
    path: Path


def read_dataset(root: str | Path) -> list[Clip]:
    root = Path(root)
    with open(root / "stt.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    clips = []
    for row in rows:
        path = root / "audios" / f"{row['id']}.wav"
        if not path.exists():
            raise FileNotFoundError(f"{path} listed in stt.csv but missing")
        clips.append(Clip(row["id"], row["text"], path))
    return clips


def write_csv(root: Path, clips: list[Clip]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "stt.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "text"])
        for c in clips:
            w.writerow([c.id, c.text])


def degrade_dataset(src: str | Path, dst: str | Path, config: PhoneLineConfig, seed: int = 0,
                    echo_from_other_clips: bool = True) -> Path:
    """Degrade every clip in `src`, writing a Calibrate-layout folder at `dst`.

    When the config enables echo, another clip from the same dataset plays the
    part of the bot's voice (a different, deterministic one per clip).
    """
    clips = read_dataset(src)
    dst = Path(dst)
    out = []
    for i, clip in enumerate(clips):
        x, sr = audio.load(clip.path)
        far = None
        far_sr = None
        if config.echo.enabled and echo_from_other_clips and len(clips) > 1:
            other = clips[(i + 1 + seed) % len(clips)]
            if other.id == clip.id:
                other = clips[(i + 2) % len(clips)]
            far, far_sr = audio.load(other.path)
        result = degrade(x, sr, config, seed=_clip_seed(seed, clip.id), far_end=far, far_end_sr=far_sr)
        result.metadata["clip_id"] = clip.id
        path = dst / "audios" / f"{clip.id}.wav"
        result.save(path)
        out.append(Clip(clip.id, clip.text, path))
    write_csv(dst, out)
    (dst / "phoneline.json").write_text(json.dumps({"seed": seed, **config.to_dict()}, indent=2))
    return dst


def _clip_seed(seed: int, clip_id: str) -> int:
    # stable across runs and machines (unlike hash()), different per clip
    return (seed * 1_000_003 + sum((i + 1) * ord(c) for i, c in enumerate(clip_id))) % (2**32)


def sweep(src: str | Path, dst: str | Path, base: PhoneLineConfig, grid: dict[str, list], seed: int = 0) -> Path:
    """Degrade `src` under every combination in `grid` (dotted setting -> values).

    Example grid: {"noise.snr_db": [30, 10, 0], "codec.name": ["g711u", "amrnb"]}
    writes dst/<condition>/ for 6 conditions plus dst/conditions.csv.
    """
    dst = Path(dst)
    keys = list(grid)
    rows = []
    for values in itertools.product(*(grid[k] for k in keys)):
        cfg = base
        for k, v in zip(keys, values):
            cfg = cfg.override(k, str(v))
        name = "__".join(f"{_short(k)}={v}" for k, v in zip(keys, values)) or "base"
        cfg.name = name
        degrade_dataset(src, dst / name, cfg, seed=seed)
        rows.append({"condition": name, **dict(zip(keys, values))})
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "conditions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", *keys])
        w.writeheader()
        w.writerows(rows)
    return dst


def _short(key: str) -> str:
    parts = key.split(".")
    return parts[-2] if parts[-1] == "name" and len(parts) > 1 else parts[-1]


def make_reference_copy(src: str | Path, dst: str | Path) -> Path:
    """Copy `src` resampled to 16 kHz with no degradation: the "clean" row of every comparison."""
    clips = read_dataset(src)
    dst = Path(dst)
    out = []
    for clip in clips:
        x, _ = audio.load(clip.path, 16000)
        path = dst / "audios" / f"{clip.id}.wav"
        audio.save(path, x.astype(np.float32), 16000)
        out.append(Clip(clip.id, clip.text, path))
    write_csv(dst, out)
    return dst
