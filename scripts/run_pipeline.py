"""Compatibility entry point for the supported synthetic benchmark."""
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from neuroadapt_x.cli import main
    raise SystemExit(main(["benchmark", *sys.argv[1:]]))
