"""CPU-only command line for research demonstrations."""
import argparse
import json
from pathlib import Path
import sys
from . import __version__
from .benchmark import run_benchmark


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="neuroadapt-x", description="Offline synthetic neural decoder benchmark")
    parser.add_argument("--version", action="version", version=__version__)
    p = parser.add_subparsers(dest="command", required=True)
    demo = p.add_parser("benchmark", aliases=["demo"], help="Evaluate fixed, adapted and abstaining decoders")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--windows", type=int, default=128)
    demo.add_argument("--heldout-subjects", action="store_true",
                      help="Test on different artificial subject IDs from target calibration")
    demo.add_argument("--output", type=Path, help="Write a new JSON report; never overwrite")
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(args.seed, args.windows, heldout_subjects=args.heldout_subjects)
        data = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            with args.output.open("x", encoding="utf-8") as f:
                f.write(data + "\n")
        print(data)
        return 0
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
