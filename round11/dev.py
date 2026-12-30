"""Comparable training-side pilots only. No held cases enter candidate selection."""
import argparse
from collections import defaultdict
import numpy as np
import torch

from round1.codec import check, read_npz, sha256
from round3.protocol import PACK, load_json, write
from round5.clean import digest
from round7.metrics import evaluate
from round7.exposure import describe
from round8.pilot import roster
from round9.witness import template, check_mesh, summary
from round10.pilot import scores
from round10.metrics import measure, stats
from .paths import root, tenth, SEEDS, code
from .onset import observe, stats as shoulders


@torch.no_grad()
def screen(stage, verify=False):
    torch.set_num_threads(2)
    check(stage.isidentifier(), "bad pilot label")
    target = root()/("trial_"+stage+".json")
    check(target.exists() == verify, "expected a new stage or --verify")
    base = stage == "r10"
    rig = np.load(PACK/"rest.npy", allow_pickle=False)
    display = template()[0][0]
    tasks, _ = roster()
    rows = {r["case_id"]: r for r in tasks}
    final = {}
    for seed in SEEDS:
        folder = (tenth()/"dev"/f"safe_c720_{seed}" if base else root()/"trials"/f"{stage}_{seed}")
        meta = load_json(folder/"scores.json")
        check(meta["digest"] == digest(tasks) and set(meta["cases"]) == set(rows)
              and meta["meta"]["adapter"] == load_json(tenth()/"selection.json")["models"][str(seed)]
              and (base or meta["probe"] == code("pilot")["pilot"]), "dev conditions")
        study, shown, cadence = {}, {}, []
        traces, arms, pairs, files = {}, {}, defaultdict(dict), {}
        for p in sorted(folder.glob("part_*.npz")):
            z = read_npz(p)
            files[p.name] = sha256(p)
            for key, x in zip(z["ids"].tolist(), z["motion"], strict=True):
                task = rows[key]
                act = task["action"]
                check(key not in traces and len(x) == task["future_frames"]+20, "invalid dev record")
                tag = "novel" if act == "salute" else "primary"
                for collection, rest in ((study, rig), (shown, display)):
                    collection[key] = dict(row=task, proxy=evaluate(x, task, rest, tag))
                if act == "clap":
                    cadence.append(study[key]["proxy"]["clap"])
                if act in ("clap", "salute"):
                    pairs[act][key] = check_mesh(dict(native=x[20:], rest=display), act, sweep=True)
                if act.startswith(("wave_", "point_")):
                    arms[key] = measure(x[20:, 75:135], rig, act)
                traces[key] = observe(x, display)
        check(set(traces) == set(rows) and len(arms) == 96, "missing pilot")
        def count(x):
            return dict(scores(dict(cases=x, claps=describe(cadence))))
        result = dict(study=count(study), display=count(shown), arms=stats(list(arms.values())),
                      short=stats([v for k, v in arms.items() if rows[k]["future_frames"] == 75]),
                      speed=shoulders(list(traces.values())), raised=shoulders([traces[k] for k in arms]),
                      contact={k: summary(v) for k, v in pairs.items()}, files=files, source=sha256(folder/"scores.json"))
        final[str(seed)] = result
        v = result["speed"]
        print("PILOT", stage, seed, result["study"]["passed"], result["study"]["seams"],
              result["arms"]["wave"]["full"], result["arms"]["point"]["single"], result["study"]["repeat"],
              result["display"]["salute"], v["peak_events"], v["peak"], v["join"][-1],
              [r["any_hit"] for r in result["contact"].values()], flush=True)
    doc = dict(tag=stage, results=final, methods=code("dev", "release", "pilot", "onset", "early"))
    if verify:
        check(doc == load_json(target), "different pilot measurements")
    else:
        write(target, doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stages", nargs="+")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for name in a.stages:
        screen(name, a.verify)
