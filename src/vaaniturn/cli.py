"""Command line: `vaaniturn <command> ...`. Run `vaaniturn -h` for help."""

from __future__ import annotations

import argparse
import json
import sys

from . import __version__, audio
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
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main(sys.argv[1:])
