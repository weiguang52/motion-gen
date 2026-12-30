"""Validate all draws, clipping, spikes, supervision and held-back records."""
from collections import Counter, defaultdict
import hashlib
import json

import numpy as np

from round1.codec import check, sha256
from round3.batch import SLOTS
from round3.protocol import PACK, load_json, write
from round4.baselines import OUT
from round4.batch import DATA as PARENT
from round4.windows import POOLS, EXPRESS, RISE
from .clean import project
from .sample import verified, STEPS
from .train import MILESTONES


def stability(raw, values, start, end):
    def term(k):
        return values[k][start:end]
    norms = raw[start:end, 1]
    ids = np.flatnonzero(norms > 10.)
    peaks = [{"step": int(i+start+1), "norm": float(norms[i]),
              **{k: float(term(k)[i]) for k in ("support", "support_old_gain", "upper_teacher",
                                                "teacher", "gesture", "penetration", "elevation")}}
             for i in ids]
    return dict(start=start+1, end=end, norm_spikes=len(peaks), clipped=int(sum(norms > 1.)),
                norm_stats=np.percentile(norms, [50, 95, 99, 100]).tolist(),
                support_spikes=int(sum(term("support") > 5.)),
                old_gain_spikes=int(sum(term("support_old_gain") > 5.)),
                support_stats=np.percentile(term("support"), [50, 95, 99, 100]).tolist(),
                old_gain_stats=np.percentile(term("support_old_gain"), [50, 95, 99, 100]).tolist(),
                kd_nonzero=int(sum(term("upper_teacher") > 0.)),
                local_rows=int(term("upper_rows").sum()), local_elements=int(term("local_elements").sum()),
                phase_rows=int(term("phase_rows").sum()), grad_peaks=peaks)


def audit():
    for mode in STEPS:
        path, meta = verified(mode)
    root = path.parent
    path = OUT/"data/round4.json"
    check(sha256(path) == PARENT, "data drift")
    windows = {r["id"]: r for r in load_json(path)["records"] if r["accepted"]}
    table = {r["id"]: r for r in load_json(PACK/"round3.json")["records"]}
    count, group, frames = Counter(), Counter(), Counter()
    bins = defaultdict(Counter)
    ids, labels = set(), set()
    chain = hashlib.sha256()
    step = observed = 0
    metrics = []
    terms = []
    held = set(load_json(project()/"replay.json")["quarantine"])
    file = root/"steps.jsonl"
    check(sha256(file) == meta["log_sha256"], "ledger digest")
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
                check(name not in held and not held.intersection(src["parents"]), "quarantine leakage")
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
            if step in MILESTONES:
                probe = load_json(root/f"probe_{step:04d}.json")
                check(chain.hexdigest() == probe["order"], "chronology drift")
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
    check(len(ids) == 9510 and len(meta["changes"]) == 41 and min(meta["changes"].values()) > 0,
          "unused record or parameter")
    check(values["upper_teacher"][0] == 0 and values["upper_teacher"][1:].sum() > 0
          and values["phase"].sum() > 0 and values["local_elements"].sum() > 0
          and all(np.isclose(v.sum(), meta["terms_summed"][k]) for k, v in values.items()),
          "no local distillation, phase loss or changed terms")
    halves = [stability(raw, values, start, start+2000) for start in (0, 2000)]
    return dict(stability=halves, updates=step, samples=32*step, distinct=len(ids), observations=observed,
                quotas=dict(count), future_frames=dict(frames), modes=dict(group),
                coverage={k: dict(n=len(v), three=v[90], six=v[180]) for k, v in bins.items()},
                order=chain.hexdigest(), teacher_rows=int(values["teacher_rows"].sum()),
                teacher_nonzero=int(np.sum(values["teacher"] > 0)), actions=sorted(labels),
                loss_gradient=np.percentile(raw, [0, 50, 95, 100], axis=0).tolist(),
                clipped=int(np.sum(raw[:, 1] > 1.)), steps_positive_height_hinge=int(
                    np.sum(values["penetration"] > 0)), hinge_mean=float(values["penetration"].mean()))


if __name__ == "__main__":
    data = audit()
    write(project()/"training_audit.json", data)
    print("AUDITED", data["updates"], data["samples"], data["distinct"], flush=True)
    for r in data["stability"]:
        print(r["end"], r["support_spikes"], r["old_gain_spikes"], r["norm_spikes"], r["norm_stats"])
