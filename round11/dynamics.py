"""Additional descriptive diagnostics on the existing R10 and R11 replays.

No thresholds here select a model. Measure the change of a rotation increment
even when its magnitude is unchanged (e.g. a fast reversal), and check that
angular velocity has not simply moved to another arm joint or to later frames.
"""
import argparse
import numpy as np

from round1.codec import check, read_npz, sha256, decode201
from round3.metrics import geodesic
from round3.protocol import load_json, write
from .paths import root, code, SEEDS
from .bridge import roster
from .measures import archive, source
from .surface import folder


def increments(q):
    """Relative motion in the parent frame. q starts at history frame -2."""
    check(q.ndim == 4 and q.shape[1:] == (22,3,3) and np.isfinite(q).all() and len(q) >= 26,
          "invalid basis or duration")
    q = q.astype(np.float64)
    d = q[1:]@q[:-1].swapaxes(-1, -2)
    speed = geodesic(q[1:], q[:-1])*30.
    # d[0] = inside history, d[1] = seam, d[2:25] = 23 internal steps
    shift = geodesic(d[1:], d[:-1])*30.
    spans = {"neck":[12,15], "collar":[13,14], "shoulder":[16,17],
             "elbow":[18,19], "hand":[20,21], "base":list(range(12))}
    values = {}
    for label, ix in spans.items():
        v = speed[2:25,ix]
        values[label] = float(v.max())
    values["shift"] = float(shift[:24,16:18].max())
    values["rejoin"] = float(speed[16:22,16:18].max())
    # The largest step may move outside the first 24 frames after a change.
    values["after"] = float(speed[25:,16:18].max()) if len(speed)>25 else 0.
    values["arm"] = max(values[k] for k in ("collar","shoulder","elbow","hand"))
    return values


def measure(z):
    a = np.vstack((z["past"][-2:],z["native"]))
    q = decode201(a,z["rest"])["pose_mats"]
    return increments(q)


def describe(data):
    return {k: np.round(np.percentile([v[k] for v in data],[50,95,99,100]),3).tolist()
            for k in data[0]}


def audit(seed, verify):
    models = [f"r{v}_{seed}" for v in (10,11)]
    groups = roster()
    rates, signatures = {}, {}
    result = {}
    for role in models:
        observations = {}
        speed = load_json(root()/"measures"/(role+".json"))
        signatures[role] = {}
        for tag, rows in groups.items():
            parent = archive(role,tag)
            signatures[role][tag] = sha256(source(role,tag))
            check(speed["motion"][tag]["parent"] == signatures[role][tag], "unpaired analysis")
            for task in rows:
                key = task["case_id"]
                file = folder(role,tag)/"motions"/(key+".npz")
                check(sha256(file)==parent["sha256"][key],"changed motion")
                z = read_npz(file)
                v = measure(z)
                old = speed["motion"][tag]["all_items"][key]["release"]
                check(abs(v["shoulder"]-old)<.01, "changed shoulder measure")
                observations[tag,key] = v
        check(len(observations)==2016, "missing draws")
        rates[role] = observations
        result[role] = describe(list(observations.values()))
        print("MOTION", role, result[role]["shift"], result[role]["elbow"],result[role]["hand"],flush=True)
    pairs = {}
    for group, tags in (("all",groups), ("single",("novel","primary","swap","crossed")),
                        ("sequence",("turns","stability"))):
        keys = [(t,r["case_id"]) for t in tags for r in groups[t]]
        x,y = [np.asarray([rates[m][k]["shoulder"] for k in keys]) for m in models]
        pairs[group] = dict(n=len(x), cleared=int(((x>1000.)&(y<=1000.)).sum()),
                            new=int(((x<=1000.)&(y>1000.)).sum()), common=int(((x>1000.)&(y>1000.)).sum()),
                            change=np.round(np.percentile(y-x,[5,50,95]),3).tolist())
    target = root()/f"dynamics_{seed}.json"
    data = dict(values=result, pairs=pairs, sources=signatures, recipe=code("dynamics"))
    check(target.exists()==verify,"choose compute or verify")
    if verify:
        check(load_json(target)==data,"dynamics changed")
    else:
        write(target,data)
    print("SHIFT",seed,pairs["all"])


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=SEEDS)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    audit(args.seed,args.verify)
