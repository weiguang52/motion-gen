"""Use a foreign project's root for its own model, utils and data_loaders packages."""
from pathlib import Path
import runpy
import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in {"audit", "train", "probe"}:
        raise SystemExit("launch.py {audit,train,probe} [options]")
    subcommand = sys.argv.pop(1)
    own = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(own))
    import round1
    if Path(round1.__file__).resolve().parent != own/"round1":
        raise RuntimeError("unexpected round1 package")
    sys.path[:] = [str(Path.cwd())]+[p for p in sys.path if Path(p).resolve() not in (own, own/"round1")]
    runpy.run_module("round1."+subcommand, run_name="__main__")


if __name__ == "__main__":
    main()
