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

    def synthesize(self, text: str, speed: float = 1.0, hint: str = "") -> np.ndarray: ...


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

    def synthesize(self, text: str, speed: float = 1.0, hint: str = "") -> np.ndarray:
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


class SilentTTS:
    """For tests: a quiet tone of plausible length (about 0.35 s per word)."""

    name = "silent-test"

    def synthesize(self, text: str, speed: float = 1.0, hint: str = "") -> np.ndarray:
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
