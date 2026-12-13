"""Explain saluting discrepancies without modifying the frozen success proxy."""
import argparse
from collections import Counter

import numpy as np
from round1.codec import check, decode201, read_npz, sha256
from round3.metrics import norm, range90, smooth, span
from round3.protocol import load_json, write
from round4.baselines import datasets
from round5.rig import rebase
from round7.protocol import locked
from .data import root


def describe(x, rest):
    c = decode201(x, rest)
    j = c["joints"].astype(float)
    q = c["pose_mats"].astype(float)
    basis = q[:, 0] @ q[:, 3] @ q[:, 6] @ q[:, 9]
    p = smooth((j-j[:, 9:10]) @ basis)
    right = p[:, 21]-p[:, 15]
    side = right[:, 0] < -.025
    near = norm(right) < .235
    high = right[:, 1] > -.11
    moved = norm(range90(p[:, 21]-p[:, 17]))
    ok = (side, near, high)
    count = int(span(side & near & high))
    return dict(passed=bool(count >= 7 and moved >= .12), valid=count,
                travel_cm=float(moved*100), near_cm=float(norm(right).min()*100),
                highest_cm=float(right[:, 1].max()*100),
                failures=[name for name, f in zip(("side","distance","height"), ok)
                          if span(f) < 7] + (["travel"] if moved < .12 else []),
                links_cm=[float(norm(rest[a]-rest[b])*100)
                          for a,b in ((17,19),(19,21),(12,15),(9,12),(9,14),(14,17))])


def run(trial, seed):
    rows = [r for r in locked()["novel"] if r["action"]=="salute"]
    past = datasets()[1]
    folder = root()/trial/f"r8_{seed}"/"novel"
    source = folder/"serialized.json"
    original = load_json(source)
    results = {}
    for r in rows:
        k=r["case_id"]
        path=folder/"motions"/(k+".npz")
        check(sha256(path)==original["sha256"][k],"wrong salute")
        m=read_npz(path)
        native, rest=m["native"], m["rest"]
        rig=past[r["prefix_id"]]["rest_joints"]
        study=rebase(native,rest,rig)[0]
        check(np.array_equal(native[:,3:135],study[:,3:135]),"rotation mismatch")
        cases=dict(native=describe(native,rest), normalized=describe(study,rig))
        for name,a in cases.items():
            check(a["passed"]==original["scores"][name][k]["action_ok"], "proxy drift")
        results[k]=cases
    check(len(results)==32,"partial audit")
    for name in ("native","normalized"):
        a=[v[name] for v in results.values()]
        print(trial,seed,name,sum(d["passed"] for d in a),Counter(f for d in a for f in d["failures"]),
              np.round(a[0]["links_cm"],2), {f:round(float(np.median([d[f] for d in a])),2)
              for f in ("highest_cm","near_cm","valid","travel_cm")})
    write(folder/"salute_diagnostic.json",dict(cases=results,source=sha256(source)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("trial")
    p.add_argument("seed",type=int)
    a=p.parse_args()
    check(a.trial.isidentifier() and a.seed in (20261213,20261214),"unknown trial")
    run(a.trial,a.seed)
