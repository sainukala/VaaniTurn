"""Caller voices. A voice turns text into 16 kHz mono audio.

`MacSayTTS` uses the built-in macOS voices through the `say` command: free,
offline, no accounts, and the Hindi voice "Lekha" is female. Apple's voice
licence is for personal use, so for a public release swap in an open-licensed
voice by implementing the same two-method `TTS` interface (for example
AI4Bharat Indic Parler-TTS, Apache-2.0) or play consented human recordings.
Rendered phrases are cached on disk, so rerunning a benchmark costs nothing.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol

import numpy as np

from .. import audio
from .numbers import EN_DIGITS, HI_DIGITS

SR = 16000


class TTS(Protocol):
    name: str

    def synthesize(self, text: str, speed: float = 1.0, hint: str = "", variant: int = 0) -> np.ndarray: ...


class MacSayTTS:
    """macOS `say`. Default voice Lekha (hi_IN, female) reads Hindi script and Latin-script English."""

    def __init__(self, voice: str = "Lekha", base_wpm: int = 175, cache_dir: str | Path | None = None,
                 number_voice: str | None = None, number_wpm: int = 150):
        """`number_voice`: optional second voice used only for digits and amounts (hint "digits").
        Lekha's Hindi digit words are hard to recognise (see README); an English-India voice such as
        Tara reads digit strings far more clearly, at the cost of the voice changing for those words."""
        self.voice = voice
        self.number_voice, self.number_wpm = number_voice, number_wpm
        self.base_wpm = base_wpm
        self.name = f"macos-say:{voice}"
        self.cache = Path(cache_dir) if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def synthesize(self, text: str, speed: float = 1.0, hint: str = "", variant: int = 0) -> np.ndarray:
        """`variant` > 0 renders an alternative take (slightly slower each time), used to replace a take
        that failed the intelligibility check."""
        speed = speed * (1 - 0.07 * variant)
        voice, wpm = self.voice, int(self.base_wpm * speed)
        if hint == "digits" and self.number_voice:
            voice, wpm = self.number_voice, int(self.number_wpm * speed)
            text = _english_digit_words(text)   # an English-India voice cannot read Devanagari digit words
        key = hashlib.sha1(f"{voice}|{wpm}|{text}".encode()).hexdigest()[:20]
        cached = self.cache / f"{key}.wav" if self.cache else None
        if cached and cached.exists():
            return audio.load(cached, SR)[0]
        with tempfile.TemporaryDirectory() as tmp:
            aiff, wav = Path(tmp) / "t.aiff", Path(tmp) / "t.wav"
            subprocess.run(["say", "-v", voice, "-r", str(wpm), "-o", str(aiff), "--", text], check=True)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(aiff), "-ar", str(SR), "-ac", "1", str(wav)],
                           check=True)
            x, _ = audio.load(wav, SR)
        x = _trim(x)
        if cached:
            audio.save(cached, x, SR)
        return x


def _english_digit_words(text: str) -> str:
    for hi, en in zip(HI_DIGITS, EN_DIGITS):
        text = re.sub(rf"(?<![\u0900-\u097F]){hi}(?![\u0900-\u097F])", en, text)
    return text


class ParlerTTS:
    """AI4Bharat Indic Parler-TTS (Apache-2.0): open-source, natural Hindi, female speakers "Divya" and "Rani".

    Optional and heavy (PyTorch plus a ~3.8 GB model), so it lives in its own extra:
        pip install -e '.[parler]'
    Slower than `say` (seconds per phrase on a laptop), but every phrase is cached on disk.
    The voice is chosen by a plain-English description, which also sets pace and recording quality.
    """

    MODEL = "ai4bharat/indic-parler-tts"

    def __init__(self, speaker: str = "Divya", description: str | None = None, cache_dir: str | Path | None = None,
                 device: str | None = None, seed: int = 0, english_digits: bool = True):
        """`english_digits`: read digit strings as English words with short breaks ("nine, eight, ...").
        Divya's Hindi digit words were recovered for 5 of 12 numbers by Whisper on a clean line,
        English digit words for 12 of 12 (and many Indian callers read numbers in English anyway).
        Set False to stress agents with Hindi digits, knowing the voice itself is part of the difficulty."""
        self.speaker = speaker
        self.english_digits = english_digits
        self.description = description or (
            f"{speaker} speaks at a moderate pace in a clear, close-sounding recording with very little background noise.")
        self.name = f"indic-parler:{speaker}"
        self.cache = Path(cache_dir) if cache_dir else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.seed = seed
        self._model = None

    def _load(self):
        import torch
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        self.device = self.device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self._torch = torch
        self._model = ParlerTTSForConditionalGeneration.from_pretrained(self.MODEL).to(self.device)
        self._tok = AutoTokenizer.from_pretrained(self.MODEL)
        self._desc_tok = AutoTokenizer.from_pretrained(self._model.config.text_encoder._name_or_path)

    def synthesize(self, text: str, speed: float = 1.0, hint: str = "", variant: int = 0) -> np.ndarray:
        """`variant` > 0 samples a different take (Parler is generative, so each seed sounds a bit different)."""
        description = self.description
        if speed >= 1.1:
            description = description.replace("moderate pace", "fast pace")
        elif speed <= 0.9:
            description = description.replace("moderate pace", "slow pace")
        if hint == "digits" and self.english_digits:
            text = _comma_digits(_english_digit_words(text))
        key = hashlib.sha1(f"{self.name}|{description}|{self.seed + variant}|{text}".encode()).hexdigest()[:20]
        cached = self.cache / f"{key}.wav" if self.cache else None
        if cached and cached.exists():
            return audio.load(cached, SR)[0]
        if self._model is None:
            self._load()
        self._torch.manual_seed(self.seed + variant)
        d = self._desc_tok(description, return_tensors="pt").to(self.device)
        p = self._tok(text, return_tensors="pt").to(self.device)
        out = self._model.generate(input_ids=d.input_ids, attention_mask=d.attention_mask,
                                   prompt_input_ids=p.input_ids, prompt_attention_mask=p.attention_mask)
        x = audio.resample(out.cpu().numpy().squeeze().astype(np.float32), self._model.config.sampling_rate, SR)
        x = _trim(x / max(1e-6, float(np.abs(x).max())) * 0.7)
        if cached:
            audio.save(cached, x, SR)
        return x


def _comma_digits(text: str) -> str:
    """'double nine eight' -> 'double nine, eight': a short break between digits helps the voice and the listener."""
    words, out = text.split(), []
    for w in words:
        if out and out[-1] in ("double", "triple"):
            out[-1] += f" {w}"
        else:
            out.append(w)
    return ", ".join(out)


class SilentTTS:
    """For tests: a quiet tone of plausible length (about 0.35 s per word)."""

    name = "silent-test"

    def synthesize(self, text: str, speed: float = 1.0, hint: str = "", variant: int = 0) -> np.ndarray:
        n = int(SR * 0.35 * max(1, len(text.split())) / speed)
        t = np.arange(n) / SR
        return (0.1 * np.sin(2 * np.pi * 180 * t) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def _trim(x: np.ndarray, floor: float = 0.004, keep_s: float = 0.06) -> np.ndarray:
    """Cut the leading/trailing silence `say` adds, so pauses we insert are the only pauses."""
    loud = np.where(np.abs(x) > floor)[0]
    if loud.size == 0:
        return x
    k = int(keep_s * SR)
    return x[max(0, loud[0] - k): loud[-1] + k]


class VerifiedTTS:
    """Wraps a voice and uses, for each phrase, the take that passed the intelligibility check.

    The take numbers live in a small JSON manifest written by `vaaniturn verify-caller`
    (see caller/verify.py). Phrases not in the manifest use take 0.
    """

    def __init__(self, base: TTS, manifest: str | Path):
        import json

        self.base = base
        self.path = Path(manifest)
        data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        self.takes: dict[str, int] = data.get("takes", {}).get(base.name, {})
        self.name = f"{base.name}+verified"

    def synthesize(self, text: str, speed: float = 1.0, hint: str = "", variant: int = 0) -> np.ndarray:
        return self.base.synthesize(text, speed, hint, variant or self.takes.get(text, 0))
