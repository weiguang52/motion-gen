"""Validate actual chronological updates, coverage and continuity, not just recipe settings."""
import json
import hashlib
from collections import Counter, defaultdict

import numpy as np

from round1.codec import check, sha256
from round3.batch import SLOTS
from round3.protocol import PACK, load_json
from .baselines import OUT
from .batch import DATA
from .sample import trained
from .windows import POOLS, EXPRESS, RISE


def history(mode):
    files = []
    if mode == "extend":
        files += history("pilot")
    path, info = trained(mode)
    source = path.parent/"steps.jsonl"
    check(sha256(source) == info["log_sha256"], "training log drift")
    files.append((source, info))
    return files


def audit(mode):
    path = OUT/"data/round4.json"
    check(sha256(path) == DATA, "data drift")
    windows = {r["id"]: r for r in load_json(path)["records"] if r["accepted"]}
    table = {r["id"]: r for r in load_json(PACK/"round3.json")["records"]}
    count, group, frames = Counter(), Counter(), Counter()
    bins = defaultdict(Counter)
    ids, labels = set(), set()
    chain = hashlib.sha256()
    step = observed = 0
    metrics = []
    terms = []
    for file, meta in history(mode):
        check(meta["continued_from"] == step, "wrong continuation boundary")
        with file.open() as log:
            for line in log:
                row = json.loads(line)
                step += 1
                check(step == row["step"] and row["norm"] > 0 and row["observed"] > 0,
                      "bad update")
                observed += row["observed"]
                metrics.append([row["loss"], row["norm"]])
                terms.append(row["terms"])
                actual = Counter()
                for sample in row["samples"]:
                    chain.update((json.dumps(sample)+"\n").encode())
                    name, start, length, h, parts, masked = sample
                    v = windows.get(name)
                    src = table[v["source"] if v else name]
                    k = src["pool"]
                    check((k in POOLS) == bool(v) and 0 <= h < length <= 360 and start == 0,
                          "window provenance or length")
                    if v:
                        check(h == 20 and v["future"] == length-h and v["pool"] == k,
                              "wrong duration")
                        bins[k][length-h] += 1
                        group[v["mode"]] += 1
                        if k in EXPRESS:
                            labels.add(src["action"])
                    else:
                        check(length == src["frames"], "original length mismatch")
                    actual[k] += 1
                    frames[k] += length-h
                    ids.add(name)
                check(actual == SLOTS, "pool quota drift")
                count.update(actual)
        check(step == meta["updates"] and chain.hexdigest() == meta["order"]
              and frames == meta["future"] and len(ids) == meta["distinct"]
              and all(meta["exposures"][k] == v for k, v in count.items()), "ledger mismatch")
    raw = np.asarray(metrics)
    values = {k: np.asarray([v[k] for v in terms]) for k in terms[0]}
    check(np.isfinite(raw).all() and all(np.isfinite(v).all() for v in values.values())
          and sum(count.values()) == 32*step and len(labels) == 10, "missing exposure")
    check(all(set().union(*(set(bins[k]) for k in pools)) == set(range(90, 181))
              for pools in (EXPRESS, RISE))
          and values["teacher"][0] == 0 and values["teacher"][1:].sum() > 0
          and values["penetration"].sum() > 0, "missing duration or auxiliary loss")
    return dict(updates=step, samples=32*step, distinct=len(ids), observations=observed,
                quotas=dict(count), future_frames=dict(frames), modes=dict(group),
                coverage={k: dict(n=len(v), three=v[90], six=v[180]) for k, v in bins.items()},
                order=chain.hexdigest(), teacher_rows=int(values["teacher_rows"].sum()),
                teacher_nonzero=int(np.sum(values["teacher"] > 0)), actions=sorted(labels),
                loss_gradient=np.percentile(raw, [0, 50, 95, 100], axis=0).tolist(),
                clipped=int(np.sum(raw[:, 1] > 1.)), steps_positive_height_hinge=int(
                    np.sum(values["penetration"] > 0)), hinge_mean=float(values["penetration"].mean()))
