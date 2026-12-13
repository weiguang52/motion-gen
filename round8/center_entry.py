"""Run from the HY backend directory, with our package names isolated."""
from pathlib import Path
import sys

COMMANDS = ("pilot", "sample", "worker")


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit("choose " + ", ".join(COMMANDS))
    name = sys.argv.pop(1)
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != here]
    sys.path.insert(0, str(here.parent))
    try:
        import round1, round3, round4, round5, round6, round7, round8
        for p in (round1, round3, round4, round5, round6, round7, round8):
            if Path(p.__file__).resolve().parent != here.parent / p.__name__:
                raise RuntimeError("wrong project checkout")
    finally:
        sys.path.pop(0)
    sys.path.insert(0, str(Path.cwd()))
    if name == "worker":
        from round5.worker import main as serve
        from round8.center_graph import CenterWorker
        serve(CenterWorker)
    else:
        if len(sys.argv) != 3 or sys.argv[1] not in ("20261213", "20261214"):
            raise SystemExit("expected <seed> <trial>")
        seed = int(sys.argv[1])
        if name == "pilot":
            from round8.center_dev import pilot
            if sys.argv[2] != "prior_dev":
                raise SystemExit("pilot must use prior_dev")
            pilot(seed)
        else:
            from round8.center import main as draw
            if sys.argv[2] != "centered":
                raise SystemExit("separate sampler output required")
            draw(seed, sys.argv[2])


if __name__ == "__main__":
    main()
