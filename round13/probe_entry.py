"""Isolate diagnostic imports, like the frozen Round 11 worker entry."""
import importlib
from pathlib import Path
import runpy
import sys


def main():
    if len(sys.argv) < 2 or sys.argv.pop(1) != "worker":
        raise SystemExit("expected worker")
    here = Path(__file__).resolve().parent
    sys.path[:] = [p for p in sys.path if Path(p).resolve() != here]
    sys.path.insert(0, str(here.parent))
    try:
        for i in (1, *range(3, 14)):
            module = importlib.import_module("round"+str(i))
            if Path(module.__file__).resolve().parent != here.parent/module.__name__:
                raise RuntimeError("wrong checkout")
    finally:
        sys.path.pop(0)
    sys.path.insert(0, str(Path.cwd()))
    runpy.run_module("round13.probe_worker", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
