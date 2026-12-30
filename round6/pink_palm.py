"""Offline audit of changed solver inputs across the wrist projection.

Only exact numerical identities of all fields used by Pink may reuse a
verified result. Re-solve every other case with the same time base.
"""
import argparse
from multiprocessing import get_context

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round4.baselines import datasets
from .config import SEEDS, output, code_id
from . import pink_audit as pk


def run(seed):
    root = output()
    name = "r6_"+str(seed)
    base = root/str(seed)
    ref = root/"ik"/(name+".json")
    initial = load_json(ref)
    check(initial["audit"] == code_id("pink_audit") and not initial["probe"], "unmatched solver")
    old, new = [base/exp/"anchored"/name for exp in ("http", "palm")]
    check(initial["source"] == sha256(old/"serialized.json"), "old results changed")
    result = load_json(new/"serialized.json")
    sets, pk.PAST = datasets()
    cases, pending = {}, []
    for r in sets["primary"]:
        if not r["prefix_id"]:
            continue
        key = r["case_id"]
        digest = result["sha256"][key]
        prev = initial["cases"][key]
        p, q = [v/"motions"/(key+".npz") for v in (old,new)]
        check(sha256(p)==prev["input_sha256"] and sha256(q)==digest,"changed source")
        with np.load(p,allow_pickle=False) as a, np.load(q,allow_pickle=False) as b:
            # Wrists are leaves. Body FK uses only the root and rotations
            # through the elbows. Both neck and head lie inside this prefix.
            same = np.array_equal(a["rest"],b["rest"]) and np.array_equal(a["native"][:,:123],b["native"][:,:123])
        if same:
            cases[key] = dict(prev,input_sha256=digest,reused=True)
        else:
            pending.append((name,new,key,digest,r["prefix_id"],r["condition"],r["future_frames"]))
    print("NEW_INPUTS",name,len(pending),flush=True)
    if pending:
        with get_context("fork").Pool(6) as pool:
            for _,k,v in pool.imap_unordered(pk.evaluate_one,pending,chunksize=2):
                cases[k]=dict(v,reused=False)
    check(len(cases)==600,"incomplete IK")
    cases=dict(sorted(cases.items()))
    summary={key:pk.summary([v for v in cases.values() if key=="all" or v["kind"]==key],initial["axes"])
             for key in ("all","rise","express","hold")}
    write(root/"ik"/(name+"_palm.json"),dict(seed=seed,ref=sha256(ref),source=sha256(new/"serialized.json"),
          repeated=len(pending),stats=summary,cases=cases,audit=code_id("pink_audit","pink_palm")))
    print("IK_PALM",name,summary["all"]["out"]["angle_clips"],summary["all"]["out"]["rate_clips"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    run(p.parse_args().seed)
