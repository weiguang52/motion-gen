"""Check both real self-tests and align the per-microbatch records. No model import."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .benchmark import CASES_DIGEST
from .codec import check, read_npz, sha256
from .prepare import load_json


def evidence(run, arm, pack):
    v = load_json(run/"verified.json")
    cfg = load_json(run/"config.json")
    check(all(v[k] == value for k, value in cfg.items()), "mismatched configuration")
    check(v["arm"] == arm and v["mode"] == "check" and v["updates"] == 200 and v["rank"] == 32
          and v["cases_sha256"] == CASES_DIGEST and v["pack_sha256"] == sha256(pack/"manifest.json"),
          "wrong self-check")
    check(v["reload_exact"] and all(z == 0 for z in v["initial"].values()), "init or reload")
    last = v["final"]
    check(last["leak_max"] == last["disabled_max"] == 0 and last["support_max"] > 0
          and last["enabled_max"] > 0, "bypass / leakage / conditioning")
    for name in ("__init__", "adapter", "backends", "batch", "benchmark", "codec", "launch",
                 "prepare", "train"):
        key = name+".py"
        check(sha256(Path(__file__).parent/key) == cfg["code"][key], "code changed "+key)
    delta = run/"adapter_0200.npz"
    check(sha256(delta) == v["checkpoints"]["200"], "self-check checkpoint changed")
    weights = read_npz(delta)
    check(sum(w.size for w in weights.values()) == v["trainable"] and
          all(np.isfinite(w).all() for w in weights.values()), "invalid delta")
    check(set(weights) == set(v["changes"]) and all(d > 0 for d in v["changes"].values()),
          "untrained parameter")
    history = [json.loads(s) for s in (run/"steps.jsonl").read_text().splitlines()]
    check([s["step"] for s in history] == list(range(1, 201)), "step gap")
    check(all(math.isfinite(s["loss"]) and math.isfinite(s["grad_norm_before_clip"])
              and s["grad_norm_before_clip"] > 0 and s["supervised"] > 0 and
              len(s["samples"]) == v["effective_batch"] for s in history), "invalid update")
    tape = [row for s in history for row in s["samples"]]
    digest = hashlib.sha256("".join(json.dumps(row)+"\n" for row in tape).encode()).hexdigest()
    check(v["sample_order_sha256"] == digest, "corrupt sample log")
    check(sum(s["supervised"] for s in history) == v["observed_features"], "supervision count")
    return v, tape


def paired(hy, v2, pack):
    a, sa = evidence(hy, "hy", pack)
    b, sb = evidence(v2, "v2", pack)
    check(sa == sb and all(a[k] == b[k] for k in
          ("frames", "lr", "seed", "effective_batch", "exposures", "future_frames", "distinct_sources")),
          "different training schedules")
    print("Matched", len(sa), "clips", a["distinct_sources"], "sources",
          sum(a["future_frames"].values()), "future frames")
    print(a["sample_order_sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("hy", "v2", "pack"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    paired(args.hy, args.v2, args.pack)
