"""Command line: `vaaniturn <command> ...`. Run `vaaniturn -h` for help."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

from . import __version__, audio
from .caller import ClaudeBrain, MacSayTTS, ParlerTTS, Caller, load_scenarios
from .caller.session import run_text_call
from .dataset import degrade_dataset, make_reference_copy, sweep
from .phoneline import codecs, degrade, get_preset, presets


def _config(args: argparse.Namespace):
    cfg = get_preset(args.preset)
    for item in args.set or []:
        key, _, value = item.partition("=")
        cfg = cfg.override(key.strip(), value.strip())
    return cfg


def cmd_presets(_: argparse.Namespace) -> None:
    for name, cfg in presets().items():
        print(f"{name:20s} {cfg.description}")
    print()
    amr = "real AMR-NB (opencore-amr found)" if codecs.amr_available() else \
        "opencore-amr NOT found: 'amrnb' falls back to G.723.1 (brew install opencore-amr)"
    print(f"AMR-NB: {amr}")
    print(f"ffmpeg: {'found' if codecs.ffmpeg_available() else 'NOT found (needed for g723, opus, ilbc, g726)'}")


def cmd_degrade(args: argparse.Namespace) -> None:
    cfg = _config(args)
    x, sr = audio.load(args.input)
    far, far_sr = (audio.load(args.far_end) if args.far_end else (None, None))
    result = degrade(x, sr, cfg, seed=args.seed, far_end=far, far_end_sr=far_sr)
    result.save(args.output)
    print(json.dumps({k: result.metadata[k] for k in ("preset", "codec_used", "loss") if k in result.metadata}))


def cmd_degrade_dataset(args: argparse.Namespace) -> None:
    for preset in args.preset:
        args_one = argparse.Namespace(preset=preset, set=args.set)
        out = degrade_dataset(args.input, f"{args.output}/{get_preset(preset).name}", _config(args_one), seed=args.seed)
        print(f"wrote {out}")
    if args.reference:
        print(f"wrote {make_reference_copy(args.input, f'{args.output}/reference_16k')}")


def cmd_sweep(args: argparse.Namespace) -> None:
    grid = {}
    for item in args.vary:
        key, _, values = item.partition("=")
        grid[key.strip()] = [v.strip() for v in values.split(",") if v.strip()]
    out = sweep(args.input, args.output, _config(args), grid, seed=args.seed)
    make_reference_copy(args.input, out / "reference_16k")
    print(f"wrote {out} ({out / 'conditions.csv'})")


def cmd_scenarios(args: argparse.Namespace) -> None:
    for sc in load_scenarios(args.folder).values():
        kinds = [b.kind for b in sc.beats]
        print(f"{sc.id:22s} {sc.persona.style:9s} {len(kinds):2d} beats "
              f"(pauses {sum(any('<pause=' in l for l in b.say) for b in sc.beats)}, "
              f"backchannels {kinds.count('backchannel')}, barge-ins {kinds.count('barge_in')})  {sc.title}")


def cmd_simulate(args: argparse.Namespace) -> None:
    scenarios = load_scenarios(args.folder)
    sc = scenarios[args.scenario]
    brain = ClaudeBrain(args.model) if args.claude else None
    tts = (ParlerTTS(args.voice if args.voice != "Lekha" else "Divya", cache_dir=args.cache) if args.engine == "parler"
           else MacSayTTS(args.voice, cache_dir=args.cache, number_voice=args.number_voice))
    caller = Caller(sc, tts, seed=args.seed, brain=brain)

    def echo_agent(history):
        return "जी, मैंने नोट कर लिया। क्या मैं आपकी और कुछ मदद कर सकता हूँ?"

    events = run_text_call(caller, echo_agent, get_preset(args.preset), args.output, seed=args.seed)
    for e in events:
        print(f"{e.t_start:6.1f}-{e.t_end:6.1f}s {e.who:6s} {e.kind:11s} {e.text[:70]}")


def _caller_tts(args):
    if args.engine == "parler":
        return ParlerTTS(args.voice if args.voice != "Lekha" else "Divya", cache_dir=args.cache)
    return MacSayTTS(args.voice, cache_dir=args.cache, number_voice=args.number_voice)


def cmd_call(args: argparse.Namespace) -> None:
    import asyncio

    from .call import CallRunner, LoopbackAgent, LoopbackConnector, WebSocketConnector
    from .scoring import score_turns

    sc = load_scenarios(args.folder)[args.scenario]
    caller = Caller(sc, _caller_tts(args), seed=args.seed, brain=ClaudeBrain(args.model) if args.claude else None,
                    recordings=args.recordings)
    conn = _connector(args, args.seed)
    out = args.output or f"runs/calls/{sc.id}_{args.preset}_s{args.seed}"
    rec = asyncio.run(CallRunner(caller, conn, get_preset(args.preset), seed=args.seed, polite=args.polite).run(out))
    summary = score_turns(rec.to_json())["summary"]
    print(f"{sc.id}: {rec.duration_s:.1f} s, {len(rec.caller_turns)} caller turns, ended: {rec.ended_by}")
    for k, v in summary.items():
        print(f"  {k:24s} {v}")
    print(f"recording and events: {out}")


def _judge(name: str):
    from .scoring.judge import ClaudeJudge, OllamaJudge

    if name == "none":
        return None
    if name.startswith("claude"):
        return ClaudeJudge(name.split(":", 1)[1]) if ":" in name else ClaudeJudge()
    return OllamaJudge(name.split(":", 1)[1]) if ":" in name else OllamaJudge()


def _connector(args, seed):
    from .call import LoopbackAgent, LoopbackConnector, WebSocketConnector

    if getattr(args, "samvaad", None):
        from .call.samvaad_conn import SamvaadConnector

        return SamvaadConnector.from_spec(args.samvaad)
    if args.livekit:
        from .call.livekit_conn import LiveKitConnector

        return LiveKitConnector(args.livekit, args.room, args.token, agent_identity=args.agent_identity)
    if args.ws:
        return WebSocketConnector(args.ws, args.protocol, args.sample_rate)
    return LoopbackConnector(LoopbackAgent(args.loopback, seed=seed))


def cmd_score(args: argparse.Namespace) -> None:
    from .report import call_report, run_report
    from .scoring.call_score import score_call

    root = Path(args.path)
    dirs = [root] if (root / "events.json").exists() else sorted(p.parent for p in root.rglob("events.json"))
    judge = _judge(args.judge)
    for d in dirs:
        s = score_call(d, args.folder, judge=judge, manifest=args.manifest)
        call_report(d)
        print(f"{d}: {len(s['failures'])} failures")
    if len(dirs) > 1 or args.index:
        print(f"summary: {run_report(root, args.title)}")


def cmd_bench(args: argparse.Namespace) -> None:
    import asyncio

    from .call import CallRunner
    from .caller.tts import VerifiedTTS
    from .report import call_report, run_report
    from .scoring.call_score import score_call

    scenarios = load_scenarios(args.folder)
    ids = args.scenario or list(scenarios)
    tts = _caller_tts(args)
    if args.manifest and Path(args.manifest).exists():
        tts = VerifiedTTS(tts, args.manifest)
    out = Path(args.output)
    done = []
    for preset in args.preset or ["clean_8k", "mobile_typical"]:
        for sid in ids:
            for seed in range(args.seeds):
                d = out / preset / f"{sid}_s{seed}"
                if (d / "events.json").exists() and not args.rerun:
                    done.append(d)
                    continue
                caller = Caller(scenarios[sid], tts, seed=seed, recordings=args.recordings)
                rec = asyncio.run(CallRunner(caller, _connector(args, seed), get_preset(preset), seed=seed, polite=args.polite).run(d))
                print(f"called {preset}/{sid}/s{seed}: {rec.duration_s:.0f} s, {rec.ended_by}", flush=True)
                done.append(d)
    # score after all calls, so transcription load never competes with a live agent on the same machine
    judge = _judge(args.judge)
    for d in done:
        score_call(d, args.folder, judge=judge, manifest=args.manifest)
        call_report(d)
    print(f"report: {run_report(out, args.title)}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vaaniturn", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    sp = sub.add_parser("presets", help="list phone-line presets and which codecs are available")
    sp.set_defaults(func=cmd_presets)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--set", action="append", metavar="KEY=VALUE",
                        help="override one setting, e.g. --set noise.snr_db=5 --set codec.name=opus")

    sp = sub.add_parser("degrade", parents=[common], help="degrade one WAV file")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--preset", default="mobile_typical", help="preset name or a .yaml config")
    sp.add_argument("--far-end", help="the bot's audio, needed for speakerphone echo")
    sp.set_defaults(func=cmd_degrade)

    sp = sub.add_parser("degrade-dataset", parents=[common],
                        help="degrade a Calibrate-layout folder (stt.csv + audios/) under one or more presets")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--preset", action="append", required=True)
    sp.add_argument("--reference", action="store_true", help="also write an undegraded 16 kHz copy")
    sp.set_defaults(func=cmd_degrade_dataset)

    sp = sub.add_parser("sweep", parents=[common],
                        help="degrade a dataset under a grid of conditions, for degradation curves")
    sp.add_argument("input")
    sp.add_argument("output")
    sp.add_argument("--preset", default="clean_8k", help="base config the grid varies")
    sp.add_argument("--vary", action="append", required=True, metavar="KEY=V1,V2",
                    help="e.g. --vary noise.snr_db=30,10,0 --vary codec.name=g711u,amrnb")
    sp.set_defaults(func=cmd_sweep)

    sp = sub.add_parser("scenarios", help="list and validate scenario files")
    sp.add_argument("folder", nargs="?", default="scenarios")
    sp.set_defaults(func=cmd_scenarios)

    sp = sub.add_parser("simulate", help="play one scenario against a placeholder agent and write the caller audio")
    sp.add_argument("scenario")
    sp.add_argument("output")
    sp.add_argument("--folder", default="scenarios")
    sp.add_argument("--preset", default="mobile_typical")
    sp.add_argument("--voice", default="Lekha", help="macOS voice; Lekha is the female Hindi voice")
    sp.add_argument("--cache", default="data/tts_cache")
    sp.add_argument("--number-voice", default=None, help="second voice for digits and amounts, e.g. Tara")
    sp.add_argument("--engine", choices=["say", "parler"], default="say", help="say: macOS voices; parler: Indic Parler-TTS")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--claude", action="store_true",
                    help="let a Claude model reword lines (needs ANTHROPIC_API_KEY, small API cost)")
    sp.add_argument("--model", default="claude-haiku-5-5")
    sp.set_defaults(func=cmd_simulate)

    sp = sub.add_parser("call", help="call a voice agent with one scenario and score its turn-taking")
    sp.add_argument("scenario")
    sp.add_argument("--output")
    sp.add_argument("--folder", default="scenarios")
    sp.add_argument("--preset", default="mobile_typical")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--ws", help="agent WebSocket URL; without it a local test agent is used")
    sp.add_argument("--protocol", choices=["twilio", "raw"], default="twilio")
    sp.add_argument("--sample-rate", type=int, default=8000, help="raw protocol only")
    sp.add_argument("--samvaad", help="Sarvam Voice Agents agent as org_id/workspace_id/app_id (billed per minute)")
    sp.add_argument("--livekit", help="LiveKit server URL; the caller joins --room as a participant")
    sp.add_argument("--room", default="vaaniturn")
    sp.add_argument("--token", help="LiveKit token (or set LIVEKIT_API_KEY and LIVEKIT_API_SECRET)")
    sp.add_argument("--agent-identity", help="only listen to this LiveKit participant")
    sp.add_argument("--loopback", choices=["naive", "careful", "stubborn"], default="careful")
    sp.add_argument("--engine", choices=["say", "parler"], default="say")
    sp.add_argument("--voice", default="Lekha")
    sp.add_argument("--number-voice", default="Tara")
    sp.add_argument("--cache", default="data/tts_cache")
    sp.add_argument("--claude", action="store_true")
    sp.add_argument("--model", default="claude-haiku-5-5")
    sp.add_argument("--polite", action="store_true", help="caller stops when the agent talks over it, then continues")
    sp.add_argument("--recordings", help="folder of a real person's recorded lines (docs/RECORDING_SCRIPT.md)")
    sp.set_defaults(func=cmd_call)

    sp = sub.add_parser("score", help="score recorded call(s) and write HTML reports")
    sp.add_argument("path", help="one call folder, or a folder of calls")
    sp.add_argument("--folder", default="scenarios")
    sp.add_argument("--judge", default="none", help="none | ollama[:model] | claude[:model] (task success)")
    sp.add_argument("--manifest", default="voices/divya_manifest.json")
    sp.add_argument("--index", action="store_true")
    sp.add_argument("--title", default="VaaniTurn run")
    sp.set_defaults(func=cmd_score)

    sp = sub.add_parser("bench", help="call an agent with many scenarios x phone lines x seeds, then score and report")
    sp.add_argument("output")
    sp.add_argument("--scenario", action="append")
    sp.add_argument("--preset", action="append", default=None)
    sp.add_argument("--seeds", type=int, default=1)
    sp.add_argument("--rerun", action="store_true", help="call again even if a recording exists")
    sp.add_argument("--folder", default="scenarios")
    sp.add_argument("--judge", default="none")
    sp.add_argument("--manifest", default="voices/divya_manifest.json")
    sp.add_argument("--title", default="VaaniTurn run")
    for name, kw in (("--ws", {}), ("--livekit", {}), ("--token", {}), ("--agent-identity", {}), ("--samvaad", {})):
        sp.add_argument(name, **kw)
    sp.add_argument("--protocol", choices=["twilio", "raw"], default="twilio")
    sp.add_argument("--sample-rate", type=int, default=8000)
    sp.add_argument("--room", default="vaaniturn")
    sp.add_argument("--loopback", choices=["naive", "careful", "stubborn"], default="careful")
    sp.add_argument("--engine", choices=["say", "parler"], default="say")
    sp.add_argument("--voice", default="Lekha")
    sp.add_argument("--number-voice", default="Tara")
    sp.add_argument("--cache", default="data/tts_cache")
    sp.add_argument("--polite", action="store_true", help="caller stops when the agent talks over it, then continues")
    sp.add_argument("--recordings", help="folder of a real person's recorded lines (docs/RECORDING_SCRIPT.md)")
    sp.set_defaults(func=cmd_bench)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
