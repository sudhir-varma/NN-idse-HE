"""Convenience entry point for the fixed idse-HE project."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from train import main  # noqa: E402

if __name__ == "__main__":
    main()
