"""Read sealed controls and verify freshly sampled groups before re-scoring."""
from pathlib import Path

import numpy as np

from round1.backends import WEIGHTS
from round1.codec import check, sha256
from round3.protocol import HYPER, bins, load_json
from round4.baselines import OUT, PROTOCOL
from round4.evidence import (crosscheck, directory as old_dir, read_meta as old_meta, score)
from .baseline import PILOT
from .clean import project
from .diagnose import inspect
from .sample import STEPS, verified

REFS = ("base", "pilot", "r4_single")
MODELS = REFS+tuple(STEPS)
R4_SCORES = "d4cdce03b37648bbb1bc6e003e16d3c215dc7f455c961ba6f43edeacc29bd5ef"
ABLATION = "e4edc01f01ab45710fb4a0043e0781c030660bcdeb89ea4da2a2967f01298587"


def directory(mode, tag):
    check(mode in MODELS and tag in ("primary", "swap", "explicit"), "unregistered group")
    if mode in ("base", "pilot"):
        return old_dir(mode, tag)
    return project()/"predictions"/mode/tag


def metadata(mode, tag, size):
    if mode in ("base", "pilot"):
        return old_meta(mode, tag, size)
    old = mode == "r4_single"
    source = Path(__file__).with_name("baseline.py" if old else "sample.py")
    delta = PILOT if old else sha256(verified(mode)[0])
    m = load_json(directory(mode, tag)/"complete.json")
    check(m["batch"] == 10 and m["manifest"] == PROTOCOL and m["mode"] == HYPER["hy"]
          and m["precision"] == "fp32" and m["checkpoint"] == WEIGHTS["hy"]
          and m["source"] == sha256(source) and m["adapter"] == delta and m["variant"] == mode
          and m["ablation"] == ("no_teacher" if old else "none") and m["per_model"] == size
          and len(m["files"]) == size//10 and (old or m["model_calls"] == 16), "wrong sampler")
    return m


def archives(tag, rows, modes):
    meta = {m: metadata(m, tag, len(rows)) for m in modes}
    for i, (h, n, cases) in enumerate(bins(rows, 10)):
        ids = [r["case_id"] for r in cases]
        movies = {}
        for model in modes:
            path = directory(model, tag)/f"pack_{i:03}.npz"
            check(sha256(path) == meta[model]["files"][path.name], "pack changed")
            with np.load(path, allow_pickle=False) as f:
                check(f["ids"].tolist() == ids, "wrong group/order")
                x = f["base" if model == "base" else "result"]
            check(x.shape == (len(ids), n+h, 201) and x.dtype == np.float32 and np.isfinite(x).all(),
                  "invalid raw output")
            movies[model] = x
        yield h, n, cases, movies


def collect(sets, past, modes):
    old_path = OUT/"evaluation/all/scores.json"
    ablation_path = OUT/"ablations/pilot/no_teacher.json"
    check(sha256(old_path) == R4_SCORES and sha256(ablation_path) == ABLATION, "changed R4 evidence")
    old, ablation = load_json(old_path), load_json(ablation_path)
    scores = {m: {t: {} for t in sets} for m in modes}
    checks = 0
    for tag, rows in sets.items():
        for h, n, cases, movies in archives(tag, rows, modes):
            for i, r in enumerate(cases):
                cid = r["case_id"]
                obs = past[r["prefix_id"] or "P01"]
                for m in modes:
                    x = movies[m][i]
                    check(not h or np.array_equal(x[:h], obs["hy"]), "prefix changed")
                    y = score(x, r, obs["rest_joints"])
                    if not h:
                        y["equal"] = np.array_equal(x, movies["base"][i])
                        y["max_delta"] = float(np.abs(x-movies["base"][i]).max())
                    if m in ("base", "pilot"):
                        crosscheck(old[m][tag][cid], y, cid)
                    if r["condition"] == "express":
                        if m == "r4_single" and tag == "primary":
                            for key in ("continuous_success", "warning", "floor", "action_ok", "seam_ok"):
                                check(ablation[cid][key] == y[key], "different ablation decision")
                            checks += 1
                        y["movement"] = inspect(x, h, obs["rest_joints"], r["action"])
                        check(y["movement"]["raw"] == y["action_ok"], "diagnostic drift")
                    check(cid not in scores[m][tag], "duplicate assessment")
                    scores[m][tag][cid] = y
        check(all(len(scores[m][tag]) == len(rows) for m in modes), "incomplete evidence")
        print("verified", tag, len(rows), list(modes), flush=True)
    check(checks == 200, "incomplete ablation")
    return scores
