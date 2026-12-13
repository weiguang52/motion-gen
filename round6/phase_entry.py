"""Separate process for a paired timing ablation. Never used by the main benchmark."""
from pathlib import Path
import sys

from entry import main


if __name__ == "__main__":
    if Path(__file__).name != "phase_entry.py" or sys.argv[1] != "worker":
        raise SystemExit("start with round6.phase_check")
    sys.argv[1] = "probe"
    main()
