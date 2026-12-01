"""The caller's "brain": which words to say for each beat.

Two kinds, same interface:

- ``ScriptedBrain`` (default, free, deterministic). Picks one of the scenario's
  alternative wordings with a seeded random choice. Every vendor gets the same
  call for the same seed, which is what a fair leaderboard needs.
- ``ClaudeBrain`` (optional, uses the Anthropic API and costs a little). Rewrites
  the chosen wording in the persona's own voice so calls sound less scripted.
  It may only change the wording: the entity placeholders and pause tags must
  survive untouched, or its answer is thrown away and the scripted line is used.
  So the ground truth the scorer relies on can never be changed by the model.

The API key is read from the ANTHROPIC_API_KEY environment variable by the
Anthropic SDK; VaaniTurn never asks for or stores it.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Any

from .scenario import PAUSE_TAG, PLACEHOLDER, Beat, Scenario

TOKEN = re.compile(r"\{\w+(?::[^}]*)?\}|<pause=[0-9.]+>")


class ScriptedBrain:
    name = "scripted"

    def say(self, beat: Beat, scenario: Scenario, rng: random.Random, history: list[dict[str, str]]) -> str:
        return beat.say[rng.randrange(len(beat.say))]


class ClaudeBrain(ScriptedBrain):
    """Rewrites each line in the persona's voice. Default model is the cheapest Claude."""

    def __init__(self, model: str = "claude-haiku-5-5", client: Any = None, temperature: float = 0.8):
        self.model = model
        self.temperature = temperature
        self._client = client
        self.name = f"claude:{model}"
        self.rejected = 0

    @property
    def client(self):
        if self._client is None:
            import anthropic  # imported lazily: only needed when this brain is used

            self._client = anthropic.Anthropic()
        return self._client

    def say(self, beat: Beat, scenario: Scenario, rng: random.Random, history: list[dict[str, str]]) -> str:
        line = super().say(beat, scenario, rng, history)
        try:
            out = self._rewrite(line, beat, scenario, history)
        except Exception:
            self.rejected += 1
            return line
        if Counter(TOKEN.findall(out)) != Counter(TOKEN.findall(line)):
            self.rejected += 1
            return line
        return out

    def _rewrite(self, line: str, beat: Beat, scenario: Scenario, history: list[dict[str, str]]) -> str:
        p = scenario.persona
        recent = "\n".join(f"{h['who']}: {h['text']}" for h in history[-6:]) or "(call just started)"
        prompt = (
            f"You are writing one line for a phone caller in a test call.\n"
            f"Caller: {p.name}, {p.age}, {p.city}; style: {p.style}. Goal: {scenario.caller_goal}\n"
            f"Conversation so far:\n{recent}\n\n"
            f"Line to say (Hindi in Devanagari mixed with English words, the way people speak Hinglish):\n{line}\n\n"
            "Rewrite it once, in the caller's natural voice, same meaning, similar length. "
            "Keep every {placeholder} and <pause=N> tag exactly as written, character for character. "
            "Reply with the line only."
        )
        msg = self.client.messages.create(model=self.model, max_tokens=300, temperature=self.temperature,
                                          messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


__all__ = ["ScriptedBrain", "ClaudeBrain", "PAUSE_TAG", "PLACEHOLDER"]
