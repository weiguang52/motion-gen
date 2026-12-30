"""Blind replay of the R5 scoring code; frozen metrics never enter generation."""
import argparse

import numpy as np

from round1.codec import check, decode201, sha256, read_npz
from round3.metrics import geodesic
from round3.protocol import bins, load_json, write
from round4.baselines import datasets, PROTOCOL
from round4.compare import differences
from round4.evidence import score
from round5.clean import project
from round5.compare import details
from round5.diagnose import inspect
from round5.stress import event
from .checks import supplemental
from .config import output, PARENT, SEEDS
from .sample import recipe


def passes(items, scores, key="continuous_success"):
    return int(sum(scores[i["case_id"]][key] for i in items))


def cohort(rows, data):
    out = {}
    for kind in ("express", "hold", "rise"):
        group = [r for r in rows if r["condition"] == kind]
        if not group:
            continue
        m = [data[r["case_id"]] for r in group]
        out[kind] = dict(n=len(group), passed=passes(group, data), warning=passes(group,data,"warning"),
                         over740=int(sum(v["angular_peak"] > 740 for v in m)),
                         peak_pct=np.percentile([v["angular_peak"] for v in m],[50,95,100]).tolist(),
                         seam=passes(group, data, "seam_ok"))
    out["seam"] = passes([r for r in rows if r["prefix_id"]], data, "seam_ok")
    out["side"] = passes([r for r in rows if r["condition"] == "express"
                          and r["action"].endswith(("_l", "_r"))], data)
    singles = [r for r in rows if not r["prefix_id"]]
    if singles:
        out["no_history"] = passes(singles, data, "success")
        out["bitwise"] = passes(singles, data, "equal")
        out["daily"] = passes([r for r in singles if r["action"] in
                               ("walk", "jump", "left", "right", "sit", "bow")], data, "success")
    return out


def motions(seed, name, rows):
    d = output()/str(seed)
    source = d/"predictions"/name
    meta = load_json(source/"complete.json")
    check(meta["adapter"] == PARENT and meta["head"] == load_json(d/"verified.json")["sha256"]
          and meta["seed"] == seed and meta["manifest"] == PROTOCOL and meta["model_calls"] == 16
          and meta["source"] == recipe() and meta["per_model"] == len(rows) and meta["batch"] == 10,
          "wrong model, sampler, code or number of cases")
    old = project()/"predictions/r5_4k"/name
    if name in ("primary","swap","explicit"):
        prev = load_json(old/"complete.json")
        check(prev["adapter"] == PARENT and prev["checkpoint"] == meta["checkpoint"]
              and prev["mode"] == meta["mode"], "wrong baseline")
    for i, (h, n, batch) in enumerate(bins(rows, 10)):
        p = source/f"pack_{i:03}.npz"
        check(sha256(p) == meta["files"][p.name], "corrupt sample")
        actual = read_npz(p)
        ids = [r["case_id"] for r in batch]
        check(actual["ids"].tolist() == ids and actual["result"].shape == (len(batch), n+h, 201)
              and np.isfinite(actual["result"]).all(), "wrong sample")
        peer = [None]*len(batch)
        if name in ("primary","swap","explicit"):
            check(sha256(old/p.name) == prev["files"][p.name], "reference drift")
            reference = read_npz(old/p.name)
            check(reference["ids"].tolist() == ids, "reference order")
            peer = reference["result"]
        yield from zip(batch, actual["result"], peer)

def diagnose(x, r, rest):
    motion = decode201(x, rest)
    j, q = motion["joints"][19:], motion["pose_mats"][19:]
    av = geodesic(q[1:], q[:-1])*30.
    frame, joint = np.unravel_index(av.argmax(), av.shape)
    w = j[1:, 20:22, 1].min(1)
    dv = np.abs(np.diff(j[:, 0, 1]))
    return dict(peak_frame=int(frame), joint=int(joint), peak=float(av.max()),
                wrist_min_cm=float(w.min()*100.), wrist_low=int((w < -.05).sum()),
                hip_step_cm=float(dv.max()*100.), hip_rate_m_s=float(dv.max()*30.))


def tabs(scores, rows):
    keys = sorted(set(r["probe"] for r in rows))
    out = {}
    for k in keys:
        group = [r for r in rows if r["probe"] == k]
        vals = [scores[r["case_id"]] for r in group]
        out[k] = dict(n=len(group), passed=passes(group, scores, "joint_decision"),
                      seam=passes(group, scores, "seam_ok"),
                      dy_cm=float(np.median([a["hip_step_cm"] for a in vals])),
                      peak=int(sum(v["angular_peak"] > 740 for v in vals)),
                      wrists=int(sum(v["wrist_low"]>0 for v in vals)))
    return out


def evaluate(seed):
    d = output()/str(seed)
    sets, past = datasets()
    extra, more = supplemental()
    past.update(more)
    data, result = {}, {}
    for tag, rows in {**sets, **extra}.items():
        stats = {}
        for r, x, peer in motions(seed, tag, rows):
            cid, pid = r["case_id"], r["prefix_id"]
            h = past[pid or "P01"]
            rest = h["rest_joints"]
            check(cid not in stats and (not pid or np.array_equal(x[:20],h["hy"])), "broken prefix")
            v = score(x, r, rest) if tag in sets else event(x, r, h)
            if not pid:
                v.update(equal=np.array_equal(x,peer), max_delta=float(np.abs(x-peer).max()))
            else:
                v.update(diagnose(x,r,rest))
                if r["condition"] == "express":
                    v["movement"] = inspect(x,20,rest,r["action"])
            stats[cid] = v
        data[tag] = stats
        result[tag] = cohort(rows,stats) if tag in sets else tabs(stats,rows)
        print(tag, result[tag], flush=True)
    base = load_json(project()/"evaluation/all/scores.json")["r5_4k"]
    result["paired"] = differences(sets["primary"], data, base)
    result["by_action"] = details(sets, {k:data[k] for k in sets})
    result["base"] = {tag:cohort(rows,base[tag]) for tag,rows in sets.items()}
    check(len(data["primary"]) == 760 and len(data["swap"]) == 600
          and len(data["extra"]) == 160 and len(data["explicit"]) == 200
          and len(data["crossover"]) == 120, "missing results")
    write(d/"scores.json", data)
    result["scores"] = sha256(d/"scores.json")
    write(d/"offline.json", result)
    print("SCORED", seed, result["scores"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True, choices=SEEDS)
    evaluate(p.parse_args().seed)
