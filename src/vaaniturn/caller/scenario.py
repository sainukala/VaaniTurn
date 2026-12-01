"""Scenario files: who the caller is, what they want, what they say, and what the agent must do.

A scenario is a YAML file (see scenarios/). The caller's lines are *beats*. Each
beat says when it happens, what is said, and what a good agent does in
response, which is the ground truth the week 4 scorer reads.

Line markup inside `say`:
    {pincode}                  entity spoken with its default style
    {phone:mixed:4:1.2}        entity, digit style (hi|en|mixed), digits per group, pause between groups (s)
    {amount:hi}                amount in Hindi words ("पंद्रह हज़ार तीन सौ"); `en` for English words
    <pause=1.5>                real silence of 1.5 s inside the line (a mid-sentence hesitation)
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from . import numbers

ENTITY_TYPES = {"pincode", "phone", "amount_inr", "name", "date", "account_last4", "otp", "text"}
KINDS = {"respond", "backchannel", "barge_in"}
EXPECTATIONS = {"keep_talking", "yield", "wait_for_me", "none"}
PLACEHOLDER = re.compile(r"\{(\w+)(?::([^}]*))?\}")
PAUSE_TAG = re.compile(r"<pause=([0-9.]+)>")
NUM_OPEN, NUM_CLOSE = "\u2987", "\u2988"   # private markers around spoken numbers


@dataclass
class Entity:
    key: str
    type: str
    value: str          # always stored as text; digits for numeric types
    spoken_default: str = ""   # default style, e.g. "hi" or "mixed:4:1.0"


@dataclass
class Beat:
    id: str
    say: list[str]                       # alternative wordings; one is picked per call by seed
    kind: str = "respond"                # respond | backchannel | barge_in
    # respond: speaks `delay_s` after the agent's turn ends.
    # backchannel / barge_in: speaks `offset_s` after the agent starts its turn.
    delay_s: float | None = None         # None: use the persona's usual reaction time
    offset_s: float = 2.0
    expect: str = "none"                 # what a good agent does while / after this is said
    expect_entity: list[str] = field(default_factory=list)   # entity keys the agent must read back right later
    note: str = ""


@dataclass
class Persona:
    name: str = "Caller"
    age: int = 35
    city: str = ""
    style: str = "calm"                  # calm | hesitant | rushed
    speech_rate: float = 1.0             # 1.0 normal; 1.2 fast, 0.85 slow
    notes: str = ""


@dataclass
class Scenario:
    id: str
    title: str
    domain: str
    agent_task: str                      # what the agent being tested is supposed to do
    caller_goal: str
    success: list[str]                   # human-readable success criteria; checked by the week 4 judge
    persona: Persona
    entities: dict[str, Entity]
    beats: list[Beat]
    tags: list[str] = field(default_factory=list)

    # ------------------------------------------------------------- loading ----
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Scenario":
        entities = {}
        for e in d.get("entities", []):
            if e["type"] not in ENTITY_TYPES:
                raise ValueError(f"{d['id']}: entity '{e['key']}' has unknown type '{e['type']}'")
            entities[e["key"]] = Entity(e["key"], e["type"], str(e["value"]), e.get("spoken", ""))
        beats = []
        for b in d["beats"]:
            say = b["say"] if isinstance(b["say"], list) else [b["say"]]
            beat = Beat(id=b["id"], say=say, kind=b.get("kind", "respond"), delay_s=(float(b["delay_s"]) if "delay_s" in b else None),
                        offset_s=float(b.get("offset_s", 2.0)), expect=b.get("expect", "none"),
                        expect_entity=list(b.get("expect_entity", [])), note=b.get("note", ""))
            beats.append(beat)
        sc = cls(id=d["id"], title=d["title"], domain=d["domain"], agent_task=d["agent_task"],
                 caller_goal=d["caller_goal"], success=list(d["success"]), persona=Persona(**d.get("persona", {})),
                 entities=entities, beats=beats, tags=list(d.get("tags", [])))
        sc.validate()
        return sc

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Scenario":
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def validate(self) -> None:
        ids = [b.id for b in self.beats]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{self.id}: duplicate beat ids")
        if not self.beats or self.beats[0].kind != "respond":
            raise ValueError(f"{self.id}: first beat must be kind 'respond'")
        for b in self.beats:
            if b.kind not in KINDS:
                raise ValueError(f"{self.id}/{b.id}: unknown kind '{b.kind}'")
            if b.expect not in EXPECTATIONS:
                raise ValueError(f"{self.id}/{b.id}: unknown expect '{b.expect}'")
            for line in b.say:
                for key, _ in PLACEHOLDER.findall(line):
                    if key not in self.entities:
                        raise ValueError(f"{self.id}/{b.id}: placeholder {{{key}}} is not an entity")
            for key in b.expect_entity:
                if key not in self.entities:
                    raise ValueError(f"{self.id}/{b.id}: expect_entity '{key}' is not an entity")
        for e in self.entities.values():
            if e.type in {"pincode", "phone", "otp", "account_last4"} and not e.value.isdigit():
                raise ValueError(f"{self.id}: entity '{e.key}' ({e.type}) must be digits")
            if e.type == "pincode" and len(e.value) != 6:
                raise ValueError(f"{self.id}: pincode '{e.key}' must be 6 digits")
            if e.type == "phone" and len(e.value) != 10:
                raise ValueError(f"{self.id}: phone '{e.key}' must be 10 digits")


def load_scenarios(folder: str | Path) -> dict[str, Scenario]:
    return {sc.id: sc for sc in (Scenario.from_yaml(p) for p in sorted(Path(folder).glob("*.yaml")))}


# ------------------------------------------------------------ line expansion --

@dataclass
class Segment:
    kind: str            # "speech" | "pause"
    text: str = ""
    seconds: float = 0.0
    hint: str = ""       # "digits" or "amount" for spoken numbers, so a clearer voice can be used for them


def expand_line(line: str, scenario: Scenario, rng: random.Random) -> list[Segment]:
    """Fill entity placeholders and split the line into speech and pause segments."""

    def fill(m: re.Match) -> str:
        key, spec = m.group(1), (m.group(2) or "")
        ent = scenario.entities[key]
        parts = (spec or ent.spoken_default).split(":") if (spec or ent.spoken_default) else []
        style = parts[0] if parts else ("hi" if ent.type != "name" else "")
        if ent.type in {"pincode", "phone", "otp", "account_last4"}:
            style = style or "hi"
            group = int(parts[1]) if len(parts) > 1 and parts[1] else 0
            gap = float(parts[2]) if len(parts) > 2 and parts[2] else 0.0
            body, tag = numbers.speak_digits(ent.value, style, group, gap, rng), "d"
        elif ent.type == "amount_inr":
            body, tag = numbers.speak_amount(int(ent.value), style or "hi"), "a"
        else:
            return ent.value
        # wrap each stretch between pause tags separately, so the markers never straddle a pause
        pieces = re.split(r"(<pause=[0-9.]+>)", body)
        return "".join(p if p.startswith("<pause=") else (f"{NUM_OPEN}{tag}{p.strip()}{NUM_CLOSE}" if p.strip() else "")
                       for p in pieces)

    text = PLACEHOLDER.sub(fill, line)
    segments: list[Segment] = []
    pos = 0
    for m in PAUSE_TAG.finditer(text):
        segments += _speech(text[pos:m.start()])
        segments.append(Segment("pause", seconds=float(m.group(1))))
        pos = m.end()
    segments += _speech(text[pos:])
    return segments


def _speech(text: str) -> list[Segment]:
    """Split a stretch of text into speech segments; digit and amount words get hint='number'."""
    out: list[Segment] = []
    for piece in re.split(f"({NUM_OPEN}.*?{NUM_CLOSE})", text):
        if piece.startswith(NUM_OPEN):
            tag, body = piece[1], piece[2:-1].strip()
            if body:
                out.append(Segment("speech", body, hint="digits" if tag == "d" else "amount"))
        elif re.search(r"[A-Za-z0-9\u0900-\u0963\u0966-\u097F]", piece):  # skip punctuation-only bits ("।" is read aloud as "danda")
            out.append(Segment("speech", piece.strip()))
    return out
