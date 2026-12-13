"""Run from the HY backend directory, with our package names isolated."""
from pathlib import Path
import runpy
import sys

COMMANDS = ("train", "adapt", "pilot", "adapt_dev", "candidate", "worker", "single", "surface")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit("choose " + ", ".join(COMMANDS))
    name = sys.argv.pop(1)
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != here]
    sys.path.insert(0, str(here.parent))
    try:
        import round1, round3, round4, round5, round6, round7, round8, round9, round10
        for p in (round1, round3, round4, round5, round6, round7, round8, round9, round10):
            if Path(p.__file__).resolve().parent != here.parent / p.__name__:
                raise RuntimeError("wrong project checkout")
    finally:
        sys.path.pop(0)
    sys.path.insert(0, str(Path.cwd()))
    runpy.run_module("round10." + name, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
