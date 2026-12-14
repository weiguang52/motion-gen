"""Run from the backend's own checkout so its unqualified imports keep working."""
from pathlib import Path
import runpy
import sys


COMMANDS = ("prepare", "train", "protocol", "checks", "sample", "report",
            "parity", "latency", "controls", "uncertainty", "duration", "ground")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        print("usage: python round3/entry.py {" + ",".join(COMMANDS) + "} [arguments]")
        raise SystemExit(0 if sys.argv[1:] in (["--help"], ["-h"]) else 2)
    command = sys.argv.pop(1)
    project = Path(__file__).resolve().parents[1]
    # Direct script execution exposes round3/train.py as a top-level train module.
    # Drop that directory before importing the upstream train.internal namespace.
    package_dir = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != package_dir]
    sys.path.insert(0, str(project))
    try:
        import round1
        import round3
        for package in (round1, round3):
            if Path(package.__file__).resolve().parent != project/package.__name__:
                raise RuntimeError("package outside experiment checkout: "+package.__name__)
    finally:
        sys.path.pop(0)
    sys.path.insert(0, str(Path.cwd()))
    runpy.run_module("round3."+command, run_name="__main__")


if __name__ == "__main__":
    main()
