"""Turn the agent's side of a recorded call into timed, transcribed agent turns.

The runner records what the agent said on the right channel of call.wav and the
voiced stretches in events.json. Stretches less than `merge_gap_s` apart are one
turn (a sentence with short breaths). Each turn is transcribed with local Whisper.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import audio

_MODEL = None


def _model(name: str = "large-v3-turbo"):
    global _MODEL
    if _MODEL is None:
        from faster_whisper import WhisperModel

        _MODEL = WhisperModel(name, device="auto", compute_type="int8")
    return _MODEL


def agent_turns(call_dir: str | Path, merge_gap_s: float = 0.6, transcribe: bool = True,
                language: str | None = None) -> list[dict]:
    """`language` None decides Hindi vs English per turn: agents often answer a Hinglish caller in English,
    and forcing Hindi turns English replies into garbled Devanagari."""
    call_dir = Path(call_dir)
    cache = call_dir / "agent_turns.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    events = json.loads((call_dir / "events.json").read_text(encoding="utf-8"))
    segs = sorted(tuple(s) for s in events["agent_segments"])
    turns: list[list[float]] = []
    for s, e in segs:
        if turns and s - turns[-1][1] <= merge_gap_s:
            turns[-1][1] = max(turns[-1][1], e)
        else:
            turns.append([s, e])
    stereo, sr = sf.read(str(call_dir / "call.wav"), dtype="float32", always_2d=True)
    out = []
    tmp = Path(tempfile.mkdtemp())
    for i, (s, e) in enumerate(turns):
        text = ""
        if transcribe and e - s >= 0.3:
            clip = stereo[int(max(0, s - 0.1) * sr): int((e + 0.2) * sr), 1]
            path = tmp / f"t{i}.wav"
            audio.save(path, clip, sr)
            lang = language or _hindi_or_english(clip, sr)
            segments, _ = _model().transcribe(str(path), language=lang, beam_size=5,
                                              condition_on_previous_text=False, vad_filter=False)
            text = " ".join(x.text.strip() for x in segments)
        out.append({"start": round(s, 3), "end": round(e, 3), "text": text})
    cache.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _hindi_or_english(clip: np.ndarray, sr: int) -> str:
    """Pick Hindi or English for one agent turn. Whisper's own detection often labels spoken Hindi as
    Urdu (same spoken language, different script), which breaks entity matching, so Urdu counts as Hindi
    and only Hindi vs English is decided."""
    x16 = audio.resample(clip.astype(np.float32), sr, 16000)
    _, _, probs = _model().detect_language(x16)
    p = dict(probs)
    hindi = p.get("hi", 0.0) + p.get("ur", 0.0)
    return "en" if p.get("en", 0.0) > hindi else "hi"


def clip_wav_bytes(call_dir: str | Path, start: float, end: float, pad: float = 1.0) -> bytes:
    """A short stereo-mixed WAV of the call around [start, end], for the report."""
    import io

    stereo, sr = sf.read(str(Path(call_dir) / "call.wav"), dtype="float32", always_2d=True)
    a, b = int(max(0.0, start - pad) * sr), int(min(len(stereo) / sr, end + pad) * sr)
    mix = np.clip(stereo[a:b].sum(axis=1) * 0.8, -1, 1)
    buf = io.BytesIO()
    sf.write(buf, mix, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
