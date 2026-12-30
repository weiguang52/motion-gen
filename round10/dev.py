"""Independent, training-side comparisons. Compare original trajectories before formal export."""
import argparse
from pathlib import Path

import numpy as np

from round1.codec import check, sha256
from round3.protocol import PACK, load_json, write
from round7.learn import SEEDS
from .sources import root, ninth
from .metrics import measure, stats
from .pilot import scores


def real():
    from .bank import verified
    rig = np.load(PACK/"rest.npy", allow_pickle=False)
    data = {}
    for r, x, m in verified()[0]:
        key = r["key"] or ""
        if r["reflected"] or not key.startswith(("wave_", "point_")):
            continue
        # Fill only the missing slots with identity rotations for offline FK.
        y = x.copy().reshape(len(x), 10, 6)
        y[:, m == 0] = [1., 0., 0., 1., 0., 0.]
        data[r["id"]] = measure(y.reshape(len(y), 60), rig, key)
    return data


def dev(stage, seed):
    path = ninth()/"joint"/f"mid_{seed}" if stage == "r9" else root()/"dev"/f"{stage}_{seed}"
    doc = load_json(path/"scores.json")
    ref = load_json(root()/"dev"/f"r8_{seed}"/"scores.json")
    check(doc["digest"] == ref["digest"] and len(doc["cases"]) == 264, "development mismatch")
    rig = np.load(PACK/"rest.npy", allow_pickle=False)
    all_items = {}
    files = {}
    for file in sorted(path.glob("part_*.npz")):
        files[file.name] = sha256(file)
        with np.load(file, allow_pickle=False) as b:
            for x, k in zip(b["motion"], b["ids"], strict=True):
                r = doc["cases"][k]["row"]
                check(ref["cases"][k]["row"] == r and len(x) == 20+r["future_frames"], "task mismatch")
                if not r["action"].startswith(("wave_", "point_")):
                    continue
                all_items[str(k)] = dict(measure(x[20:, 75:135], rig, r["action"]),
                                         length=r["future_frames"])
    check(len(all_items) == 96, "missing diagnostics")
    summary = stats(list(all_items.values()))
    short = stats([v for v in all_items.values() if v["length"] == 75])
    print(stage, seed, summary, "short", short["wave"]["full"], "passed", scores(doc)["passed"], flush=True)
    return dict(aggregate=summary, short=short, cases=all_items, scores=dict(scores(doc)), files=files,
                source=sha256(path/"scores.json"), model=doc["meta"]["adapter"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+")
    for stage in p.parse_args().stages:
        check(stage.isidentifier(), "unsafe stage")
        if stage == "real":
            data = real()
            print("REAL", stats(list(data.values())), flush=True)
            item = dict(real=data, aggregate=stats(list(data.values())))
        else:
            item = {str(s): dev(stage, s) for s in SEEDS}
        write(root()/f"pilot_{stage}.json", dict(item, logic=sha256(Path(__file__).with_name("metrics.py"))))
