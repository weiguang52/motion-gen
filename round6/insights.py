"""Same-prefix paired changes with empirical history-cluster uncertainty.

These are regression cases, reused for diagnosis. Intervals describe sensitivity
to the choice of history. They are not an unseen performance guarantee.
"""
import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round4.baselines import datasets
from round5.clean import project
from .config import SEEDS, output
from .surface import root


def read(seed):
    base, role, path = root(seed, "http")
    folder = base/"anchored"/role
    http = load_json(folder/"serialized.json")
    hand = load_json(path)
    regions = load_json(output()/"regions"/(role+".json"))
    if seed:
        local = output()/str(seed)
        scored = load_json(local/"scores.json")["primary"]
        check(sha256(local/"scores.json") == load_json(local/"offline.json")["scores"], "modified scores")
    else:
        scored = load_json(project()/"evaluation/all/scores.json")["r5_4k"]["primary"]
    check(hand["role"] == http["variant"] == regions["variant"] == role
          and hand["source_sha256"] == regions["source"] == sha256(folder/"surface.json"),
          "unpaired measurements")
    rows = {}
    for r in datasets()[0]["primary"]:
        if not r["prefix_id"]:
            continue
        key = r["case_id"]
        x, s = scored[key], http["scores"]["normalized"][key]
        h, m = hand["items"][key], regions["cases"][key]
        check(h["n"] == m["n"] == r["future_frames"], "wrong clip lengths")
        rows[key] = dict(pid=r["prefix_id"], kind=r["condition"], n=h["n"],
            raw=int(x["continuous_success"]), npy=int(s["continuous_success"]),
            speed=int(x["angular_peak"] > 740), foot_flag=int(s["warning"]),
            peak=x["angular_peak"], surface_hand=m["hands"], surface_foot=m["feet"],
            mesh=m["any_low"], wrist=int(h["wrist"] < -.05), release=int(h["release"]))
    check(len(rows) == 600, "missing cases")
    return rows


def difference(a, b, keys, idx, field):
    groups = sorted({a[k]["pid"] for k in keys})
    values = []
    fraction = field in ("surface_hand", "surface_foot", "mesh")
    for pid in groups:
        rows = [k for k in keys if a[k]["pid"] == pid]
        values.append([sum(z[k][field] for k in rows) for z in (a,b)]
                      + [sum(a[k]["n"] for k in rows) if fraction else len(rows)])
    check(len(groups) == 40, "missing history")
    x = np.asarray(values)
    samples = x[idx].sum(1)
    point = x.sum(0)
    scale = 1 if field == "peak" else 100
    d = (samples[:,1]-samples[:,0])*scale/samples[:,2]
    return dict(old=float(point[0]*scale/point[2]), new=float(point[1]*scale/point[2]),
                delta=float((point[1]-point[0])*scale/point[2]),
                ci95=np.percentile(d,[2.5,97.5]).tolist(),
                lower=sum(a[k][field]>b[k][field] for k in keys),
                higher=sum(a[k][field]<b[k][field] for k in keys))


def run():
    idx = np.random.default_rng(61213).integers(40, size=(5000,40))
    ref = read(0)
    results = {}
    for seed in SEEDS:
        data = read(seed)
        check(all((x["pid"],x["kind"],x["n"]) ==
                  (data[k]["pid"],data[k]["kind"],data[k]["n"]) for k,x in ref.items()), "pair mismatch")
        stats = {}
        for task in ("express","hold","rise","all"):
            keys = [k for k,v in ref.items() if task == "all" or v["kind"] == task]
            stats[task] = {f:difference(ref, data, keys, idx, f) for f in
                             ("raw", "npy", "speed", "foot_flag", "peak", "surface_hand",
                              "surface_foot", "mesh", "wrist", "release")}
        print(seed, "rise.wrist", stats["rise"]["wrist"], "feet", stats["all"]["surface_foot"])
        results[str(seed)] = stats
    write(output()/"intervals.json",dict(bootstrap=5000,seed=61213,clusters=40,
                                        unit="pp except peak in deg/s",results=results))


if __name__ == "__main__":
    run()
