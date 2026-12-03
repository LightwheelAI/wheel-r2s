"""Validate one candidate, replay it in Newton, then score its measured states."""

import argparse
from pathlib import Path
import subprocess
import sys

from .submission import BASELINE, load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, default=BASELINE)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    candidate = args.candidate.resolve()
    load(candidate)
    if args.check_only:
        print("Candidate format passed")
        return
    if args.reference is None or not args.reference.is_file() or args.output is None:
        parser.error("Full evaluation requires a Judge reference and a fresh output directory")
    if args.output.exists():
        parser.error("Choose a fresh output directory")
    replay_dir = args.output.resolve()
    subprocess.run([sys.executable, "-m", "wheel_r2s.replay", "--candidate", str(candidate),
                    "--output", str(replay_dir)], check=True, timeout=90 * 60)
    subprocess.run([sys.executable, "-m", "wheel_r2s.score", "--reference", str(args.reference.resolve()),
                    "--replay", str(replay_dir)], check=True)


if __name__ == "__main__":
    main()
