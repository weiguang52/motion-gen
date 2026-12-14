"""Read-only breakdowns of residual misses and observed rhythm. No new pass criteria."""
from collections import Counter, defaultdict

import numpy as np

from round1.codec import check, read_npz, sha256, decode201
from round3.protocol import load_json, write
from round4.baselines import datasets
from round5.diagnose import inspect
from round5.rig import rebase
from .compare import ROLES
from .data import root
from round7.protocol import cadence
from .surface import groups, folder


def residuals(role,trial,roster,past):
    out={}
    for tag,rows in roster.items():
        path=folder(role,tag,trial)
        doc=load_json(path/"serialized.json")
        curves,causes,calibration=defaultdict(list),defaultdict(Counter),Counter()
        n=0
        for r in rows:
            if r.get("condition","express")!="express" or r["action"]=="rise":
                continue
            cid=r["case_id"]
            p=path/"motions"/(cid+".npz")
            check(sha256(p)==doc["sha256"][cid],"wrong response")
            z=read_npz(p)
            rest=past[r["prefix_id"]]["rest_joints"]
            x=rebase(z["native"],z["rest"],rest)[0]
            result=doc["scores"]["normalized"][cid]
            key=r["action"]
            if tag=="novel":
                calibration[key]+=int(result["continuous_success"]!=
                    doc["scores"]["native"][cid]["continuous_success"])
                continue
            s=inspect(x,0,rest,key)
            if not result["continuous_success"]:
                if not s["raw"]:
                    why=s["reason"]
                elif s.get("other"):
                    why="both"
                else:
                    why="support_or_join"
                causes[key][why]+=1
            if key=="clap":
                c=decode201(x,rest)
                r=cadence(c["joints"],c["pose_mats"])
                curves["frames"].extend([round(t*30) for t in r["intervals_s"]])
                curves["closures"].append(r["closures"])
            n+=1
        v=dict(misses={k:dict(c) for k,c in causes.items()},disagreement=dict(calibration))
        if curves:
            f=curves["frames"]
            v.update(repeats=len(f),closures=np.percentile(curves["closures"],[10,50,90]).tolist(),
                     near32=sum(31<=t<=33 for t in f),histogram=dict(Counter(f)))
        if tag in ("primary","swap"):
            check(n==200 and len(curves["closures"])==20,"unpaired diagnostics")
        out[tag]=v
    return out


def run(trial):
    roster=groups()
    past=datasets()[1]
    results={}
    for role in ROLES:
        z=residuals(role,trial,roster,past)
        for k,row in z.items():
            print(role,k,row["misses"],row.get("near32"),row.get("repeats"),
                  row.get("closures"),row["disagreement"])
        results[role]=z
    p=root()/trial
    write(p/"limits.json",dict(variants=results,source=sha256(p/"audit.json")))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--trial",default="http")
    args=parser.parse_args()
    check(args.trial.isidentifier(),"test folder")
    run(args.trial)
