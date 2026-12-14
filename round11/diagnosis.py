"""Read fixed probes offline. No feedback into training, service or OOD."""
import argparse
from collections import Counter
import numpy as np

from round1.codec import check, sha256, read_npz
from round3.metrics import geodesic
from round3.protocol import write, load_json
from round5.clean import digest
from round8.pilot import roster
from .paths import SEEDS, root, code
from .probe import MODES


def basis(z):
    v = z.astype(float).reshape(*z.shape[:-1], 2, 3, 2)
    def unit(a):
        length = np.linalg.norm(a, axis=-1, keepdims=True)
        check(length.min() > 1.e-5, "collapsed 6D basis")
        return a/length
    x = unit(v[..., 0])
    y = v[..., 1]
    y = unit(y-(x*y).sum(-1, keepdims=True)*x)
    return np.stack((x, y, np.cross(x, y)), -1), np.linalg.svd(v, compute_uv=False)[..., -1]


def pct(x):
    return np.round(np.percentile(x, [50, 95, 100]), 4).tolist()


def describe(x):
    q, sigma = basis(x)
    speed = 30.*geodesic(q[:, 1:], q[:, :-1])
    high = speed.max((1, 2)) > 1000.
    peak = speed.max((1, 2))
    frame = speed.max(2).argmax(1)+1
    hist = Counter(frame[high].tolist())
    stats = dict(events=int(high.sum()), peak=pct(peak), frame={str(k): v for k, v in sorted(hist.items())},
                 sigma=pct(sigma.min((1, 2))), count=len(x))
    return q, sigma, speed, stats


def record(stage, y):
    # y contains the last history frame followed by the first 24 generated frames.
    q, sig, vel, out = describe(y[:, 1:])
    q0 = basis(y[:, :1])[0]
    out["join"] = pct(geodesic(q[:, 0], q0[:, 0]).max(1)*30.)
    out["trace"] = []
    for i in range(16):
        entry = {}
        for j, k in enumerate(("dit", "local", "mix", "edge")):
            pred, axis, speed, v = describe(stage[:, i, j])
            if i == 15 and j == 3:
                v["terminal_delta"] = pct(np.abs(speed.max((1, 2))-vel.max((1, 2))))
                v["common"] = int(((speed.max((1, 2)) > 1000.) & (vel.max((1, 2)) > 1000.)).sum())
            def summary(mask):
                if not np.any(mask):
                    return {}
                return dict(sigma=pct(axis.min((1, 2))[mask]), peak=pct(speed.max((1, 2))[mask]),
                            angle=pct(geodesic(pred, q0).max((1, 2))[mask]))
            high = vel.max((1, 2)) > 1000.
            entry[k] = dict(v, event=summary(high), quiet=summary(~high))
        out["trace"].append(entry)
    return out


def run(verify):
    rows, _ = roster()
    tasks = [r for r in rows if r["action"].startswith(("wave_", "point_"))]
    results = {}
    for seed in SEEDS:
        d = root()/"probe"/str(seed)
        roles = {}
        for mode in MODES:
            p = d/(mode+".npz")
            a = load_json(p.with_suffix(".json"))
            check(a["tasks"] == digest(tasks) and a["probe"] == code("probe")
                  and a["seed"] == seed and a["mode"] == mode and sha256(p) == a["result"],
                  "changed intervention")
            z = read_npz(p)
            check(list(z["ids"]) == [r["case_id"] for r in tasks] and
                  z["stage"].shape == (96, 16, 4, 24, 12) and z["response"].shape == (96, 25, 12),
                  "incomplete probe")
            item = record(z["stage"], z["response"])
            roles[mode] = dict(a, summary=item)
            print("DEV", seed, mode, item["events"], item["peak"], item["frame"],
                  "join", item["join"], flush=True)
        check(len({roles[k]["model"] for k in MODES[3:]}) == 1, "weights changed")
        results[str(seed)] = roles
    dest = root()/"isolation.json"
    doc = dict(results=results, logic=code("diagnosis"))
    if verify:
        check(load_json(dest) == doc, "different diagnosis")
    else:
        check(not dest.exists(), "existing diagnosis")
        write(dest, doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    run(p.parse_args().verify)
