"""Make sure the caller's own voice is never the reason an agent fails.

For every caller turn that carries an entity (a phone number, pincode, amount...),
render it, transcribe it on a clean line with a strong local recogniser (Whisper
large-v3-turbo) and check every entity comes back. If one doesn't, render a
different take of the phrases in that turn and try again, up to `max_takes`.

The chosen takes are saved in a manifest that `VerifiedTTS` reads, so benchmark
runs use only takes that passed. Turns that never pass are listed in the report,
and the week 4 scorer leaves them out of entity accuracy rather than blame the agent.

    python -m vaaniturn.caller.verify data/voice_manifest.json --engine parler --seeds 3
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from .. import audio
from ..scoring.entities import judge
from .caller import Caller, assemble
from .scenario import load_scenarios
from .tts import MacSayTTS, ParlerTTS, VerifiedTTS


class Verifier:
    def __init__(self, model: str = "large-v3-turbo"):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model, device="auto", compute_type="int8")
        self.tmp = Path(tempfile.mkdtemp())

    def heard(self, x, sr: int) -> str:
        path = self.tmp / "turn.wav"
        audio.save(path, x, sr)
        segs, _ = self.model.transcribe(str(path), language="hi", beam_size=5, condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs)


def verify(manifest_path: str | Path, base_tts, scenarios_dir: str = "scenarios", seeds: int = 3,
           max_takes: int = 4, verifier: Verifier | None = None) -> dict:
    manifest_path = Path(manifest_path)
    data = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    takes: dict[str, int] = data.setdefault("takes", {}).setdefault(base_tts.name, {})
    report = data.setdefault("report", {}).setdefault(base_tts.name, {})
    verifier = verifier or Verifier()
    vtts = VerifiedTTS(base_tts, manifest_path)
    vtts.takes = takes
    for sc in load_scenarios(scenarios_dir).values():
        for seed in range(seeds):
            caller = Caller(sc, vtts, seed=seed)
            for ex in caller.exchanges():
                for turn in [ex.respond] + ex.interjections:
                    if not turn.entities:
                        continue
                    key = f"{sc.id}/{turn.beat_id}/s{seed}"
                    ok, heard, take = False, "", 0
                    for attempt in range(max_takes):
                        x, _ = assemble(turn.segments, vtts, turn.speed)
                        heard = verifier.heard(x, 16000)
                        missing = [k for k, v in turn.entities.items()
                                   if not judge(sc.entities[k].type, v, heard)]
                        if not missing:
                            ok, take = True, attempt
                            break
                        # try another take of the phrases most likely at fault: the spoken numbers first
                        bump = [s.text for s in turn.segments if s.kind == "speech" and s.hint] or \
                               [s.text for s in turn.segments if s.kind == "speech"]
                        for text in bump:
                            takes[text] = takes.get(text, 0) + 1
                    report[key] = {"ok": ok, "takes_tried": attempt + 1, "heard": heard,
                                   "entities": turn.entities}
                    print(f"{'OK ' if ok else 'BAD'} {key:45s} tries={attempt + 1} {heard[:70]}", flush=True)
                    manifest_path.parent.mkdir(parents=True, exist_ok=True)
                    manifest_path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    n = len(report)
    good = sum(r["ok"] for r in report.values())
    print(f"\n{good}/{n} entity turns verified for {base_tts.name}")
    return data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("--engine", choices=["say", "parler"], default="parler")
    p.add_argument("--voice", default=None)
    p.add_argument("--number-voice", default="Tara")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--max-takes", type=int, default=4)
    p.add_argument("--scenarios", default="scenarios")
    args = p.parse_args()
    if args.engine == "parler":
        tts = ParlerTTS(args.voice or "Divya", cache_dir="data/tts_cache_parler")
    else:
        tts = MacSayTTS(args.voice or "Lekha", cache_dir="data/tts_cache", number_voice=args.number_voice)
    verify(args.manifest, tts, args.scenarios, args.seeds, args.max_takes)


if __name__ == "__main__":
    main()
