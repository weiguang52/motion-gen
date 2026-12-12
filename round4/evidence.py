"""Rebuild motion-level evidence. Raw output is scored with the sealed Round 3 functions."""
from collections import Counter
from pathlib import Path

import numpy as np

from round1.backends import WEIGHTS
from round1.codec import check, decode201, sha256
from round3.ground import foot_ranges
from round3.metrics import measure
from round3.protocol import ROOT, HYPER, bins, load_json
from .baselines import OUT, PROTOCOL
from .sample import trained

REFERENCES = ("base", "round3")


def directory(mode, tag):
    if mode in REFERENCES:
        return ROOT/"predictions/hy" if tag == "primary" else OUT/"refs"/tag
    return OUT/"predictions"/mode/tag


def crosscheck(old, new, cid):
    for k, v in old.items():
        equal = new[k] == v if isinstance(v, bool) else np.isclose(new[k], v, rtol=1.e-5, atol=1.e-5)
        check(equal, "reference replay drift "+cid+" "+k)


def score(x, r, rig):
    h = 20 if r["prefix_id"] else 0
    c = decode201(x, rig)
    obs = measure(c, r)
    j = c["joints"][h:]
    g = foot_ranges(j)
    y = j[:, [7, 8, 10, 11], 1].min(1)
    check(abs(g[0]+g[1]-obs["bad_ground"]) < 1.e-6, "inconsistent foot warning")
    obs.update(below=g[0], above=g[1], y_neg=float((y < 0).mean()),
               warning=bool(obs["bad_ground"] > .10+1.e-8),
               below_warn=bool(g[0] > .10+1.e-8), above_warn=bool(g[1] > .10+1.e-8),
               foot_min=g[2], foot_max=g[3], negative_m=float(np.maximum(-y, 0.).mean()))
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in obs.items()}


def read_meta(mode, tag, size):
    root = directory(mode, tag)
    meta = load_json(root/"complete.json")
    if mode in REFERENCES:
        expected = load_json(ROOT/"training_audit.json")["delta"]["hy"]
    else:
        f, _ = trained(mode)
        expected = sha256(f)
        check(meta["source"] == sha256(Path(__file__).with_name("sample.py")), "inference changed")
    check(meta["batch"] == 10 and meta["manifest"] == PROTOCOL and meta["mode"] == HYPER["hy"]
          and meta["adapter"] == expected and meta["checkpoint"] == WEIGHTS["hy"]
          and meta["precision"] == "fp32" and meta["per_model"] == size, "wrong sampler")
    return meta


def archives(tag, rows, modes):
    meta = {m: read_meta(m, tag, len(rows)) for m in modes}
    for i, (h, n, rr) in enumerate(bins(rows, 10)):
        ids = [r["case_id"] for r in rr]
        movies = {}
        for mode in modes:
            path = directory(mode, tag)/f"pack_{i:03}.npz"
            check(sha256(path) == meta[mode]["files"][path.name], "archive hash")
            key = {"base": "base", "round3": "adapt"}.get(mode, "result")
            with np.load(path, allow_pickle=False) as f:
                check(f["ids"].tolist() == ids, "wrong cases")
                x = f[key]
            check(x.shape == (len(ids), n+h, 201) and np.isfinite(x).all(), "invalid shape")
            movies[mode] = x
        yield h, n, rr, movies


def collect(sets, past, modes):
    ref = load_json(ROOT/"scores.json")
    control = load_json(ROOT/"controls_hy.json")["results"]
    previous = {"base": {"primary": ref["hy_base"], "explicit": control["base_explicit"]},
                "round3": {"primary": ref["hy_2k"], "explicit": control["explicit"],
                           "swap": load_json(ROOT/"duration_hy.json")["swapped"]}}
    results = {m: {} for m in modes}
    checked = Counter()
    for tag, rows in sets.items():
        for m in modes:
            results[m][tag] = {}
        for h, n, rr, movies in archives(tag, rows, modes):
            for i, r in enumerate(rr):
                cid = r["case_id"]
                obs = past[r["prefix_id"]] if h else past["P01"]
                for mode in modes:
                    x = movies[mode][i]
                    check(cid not in results[mode][tag], "duplicate case")
                    if h:
                        check(np.array_equal(x[:h], obs["hy"]), "observed frames changed")
                    record = score(x, r, obs["rest_joints"])
                    if not h:
                        record["equal"] = np.array_equal(x, movies["base"][i])
                        record["max_delta"] = float(np.max(np.abs(x-movies["base"][i])))
                    if tag in previous.get(mode, {}):
                        crosscheck(previous[mode][tag][cid], record, cid)
                        checked[mode] += 1
                    results[mode][tag][cid] = record
        check(all(len(results[k][tag]) == len(rows) for k in modes), "missing outputs")
        print("raw scores", tag, len(rows), modes, flush=True)
    check(checked["base"] == 960 and checked["round3"] == 1560, "missing replay checks")
    return results
