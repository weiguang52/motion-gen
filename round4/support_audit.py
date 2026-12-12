"""Post-hoc check for tension between observed support and moving legs in real replay.

A step contains 32 draws. Its loss cannot be attributed to one particular row. This
analysis stratifies by the one low-replay example present in every update. There is
no removal, weighted sampling, checkpoint selection or optimizer adjustment.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from round1.codec import check, read_npz, sha256
from round3.control import bucket_map
from round3.metrics import geodesic


def discrepancy(x, h, std):
    """Mean squared change from the last clean frame in the lower-body training space."""
    check(x.ndim == 2 and x.shape[1] == 201 and 0 < h < len(x) and std.shape == (201,)
          and np.isfinite(x).all() and np.isfinite(std).all() and np.min(std) >= 0,
          "invalid motion statistics")
    valid = (np.asarray(bucket_map(201)) == 0) & (std >= .001)
    check(valid.any(), "no active lower-body channels")
    diff = (x[h:, valid]-x[h-1, valid])/std[valid]
    return float(np.square(diff.astype(float)).mean())


def band(steps):
    check(len(steps) > 0, "missing exposure")
    a = np.asarray(steps, float)
    check(a.shape[1:] == (2,) and np.isfinite(a).all(), "invalid log values")
    return dict(n=len(a), high_support=int((a[:, 0] > 5.).sum()),
                high_gradient=int((a[:, 1] > 10.).sum()), clipped=int((a[:, 1] > 1.).sum()),
                support_median=float(np.median(a[:, 0])), peak_norm=float(a[:, 1].max()))


def scan(mode):
    from round1.codec import decode201
    from round3.protocol import PACK, load_json
    from .audit import history
    from .prepare import PARENT
    from .sample import trained
    _, meta = trained(mode)
    path = Path(os.environ["HYROOT"])/"stats"/"Std.npy"
    check(sha256(path) == meta["stats"][1] and sha256(PACK/"round3.json") == PARENT,
          "different normalization or data")
    std = np.load(path, allow_pickle=False).reshape(-1)
    src = load_json(PACK/"round3.json")
    check(sha256(PACK/"rest.npy") == src["rest_sha256"], "different rest joints")
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    features = {}
    for r in src["records"]:
        if r["pool"] != "low":
            continue
        key, h = r["id"], r["prefix"]
        file = PACK/"features"/(key+".npz")
        check(sha256(file) == r["sha256"], "unverified replay")
        x = read_npz(file)["hy"]
        error = discrepancy(x, h, std)
        c = decode201(x, rest)
        rot = c["pose_mats"][h-1:, [4, 5]].astype(float)
        j = c["joints"][h-1:, [7, 8, 10, 11]]
        features[key] = dict(discrepancy=error,
                         peak_knee_increment_deg=float(geodesic(rot[1:], rot[:-1]).max()),
                         max_foot_shift_m=float(np.linalg.norm(j[1:]-j[:1], axis=-1).max()))
    keys = sorted(features, key=lambda k: (-features[k]["discrepancy"], k))
    check(len(keys) == 39, "different real low-replay set")
    selected = set(keys[:10])
    strata = {"top10": [], "other29": []}
    counter = 0
    for file, info in history(mode):
        check(counter == info["continued_from"], "invalid continuation")
        with file.open(encoding="utf8") as trace:
            for line in trace:
                item = json.loads(line)
                counter += 1
                found = [r[0] for r in item["samples"] if r[0] in features]
                check(item["step"] == counter and len(item["samples"]) == 32 and len(found) == 1,
                      "wrong low-replay quota or order")
                label = "top10" if found[0] in selected else "other29"
                strata[label].append([item["terms"]["support"], item["norm"]])
    check(counter == meta["updates"], "incomplete log")
    summary = {k: band(v) for k, v in strata.items()}
    for k, subset in (("top10", keys[:10]), ("other29", keys[10:])):
        for name in features[subset[0]]:
            v = [features[i][name] for i in subset]
            summary[k][name] = [float(min(v)), float(np.median(v)), float(max(v))]
    return dict(mode=mode, order=meta["order"], data=meta["data"], summary=summary,
                diagnostic=True, thresholds_selected_on="extend", by_record=features)


if __name__ == "__main__":
    from round3.protocol import write
    from .baselines import OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("extend", "repeat"))
    mode = parser.parse_args().mode
    record = scan(mode)
    write(OUT/(mode+"_support.json"), record)
    for label, stats in record["summary"].items():
        print(mode, label, stats, flush=True)
