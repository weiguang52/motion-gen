"""Additional paired diagnostics. No thresholds here can change the frozen scores."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from round1.codec import check, sha256, read_npz, decode201
from round3.protocol import load_json, write
from round4.baselines import datasets
from round7.compare import pair_ci
from .compare import ROLES, verify_inputs
from .data import root
from .surface import folder, groups


def spread(role, trial, rows, doc):
    # Compare two noise draws at fixed text, length and initial history.
    # No mirroring, time alignment or removal of high-variance outliers.
    pairs = defaultdict(list)
    for r in rows:
        key = (r["prefix_id"], r["prompt"], r["future_frames"])
        pairs[key].append((r["seed"],r["case_id"]))
    check(len(pairs)==96, "unpaired transfer set")
    report = defaultdict(list)
    for (_, _, n), items in pairs.items():
        check(len(items)==2 and items[0][0]!=items[1][0], "duplicate seed")
        hands = []
        for _, k in items:
            p = folder(role, "novel", trial)/"motions"/(k+".npz")
            check(sha256(p)==doc["sha256"][k], "wrong sequence")
            clip = read_npz(p)
            j = decode201(clip["native"],clip["rest"])["joints"].astype(float)
            hands.append(j[:,20:22]-j[:,16:18])
        delta = np.linalg.norm(hands[1]-hands[0],axis=-1)
        report[str(n)].append(float(np.mean(delta)*100))
    return {n:np.percentile(d,[10,50,90]).tolist() for n,d in report.items()}


def break_down(role, trial, rows, data):
    s=data["scores"]["normalized"]
    m=data["scores"]["native"]
    grouped={}
    for n in (90,180):
        f=[r["case_id"] for r in rows if r["condition"]=="express" and r["future_frames"]==n]
        grouped[str(n)]=dict(n=len(f), passed=sum(s[k]["continuous_success"] for k in f),
             displayed=sum(m[k]["continuous_success"] for k in f),
             fast=sum(s[k]["angular_peak"]>740 for k in f))
    return grouped


def subset_delta(rows,old,new):
    """Use the original CI only with eight groups. For four, report sensitivity."""
    by=defaultdict(list)
    for r in rows:
        key=r["case_id"]
        by[r.get("group",r["prefix_id"])].append(
            int(new[key]["continuous_success"])-int(old[key]["continuous_success"]))
    if len(by)==8:
        return pair_ci(rows,old,new,None)
    check(len(by)==4 and len(rows)==80 and all(len(v)==20 for v in by.values()),
          "unexpected subset coverage")
    per_group=np.array([np.mean(v)*100 for v in by.values()])
    omit=(per_group.sum()-per_group)/3
    return dict(pp=float(per_group.mean()),clusters=4,per_group=per_group.tolist(),
                leave_one_out=[float(omit.min()),float(omit.max())])


def run(trial):
    roster=groups()
    _,past=datasets()
    base=root()/trial
    result=load_json(base/"comparison.json")
    results={}
    for role in ROLES:
        obj={}
        for tag,rows in roster.items():
            doc,surface=verify_inputs(role,tag,trial,rows,past)
            check(result["variants"][role]["groups"][tag]["sha256"]==surface["source"],
                  "motion source mismatch")
            entry={}
            if tag=="novel":
                entry["spread_cm"]=spread(role,trial,rows,doc)
            if tag in ("primary","swap"):
                entry["duration"]=break_down(role,trial,rows,doc)
            if role.startswith("r8_"):
                with np.load(base/role/"surface"/(tag+".npz"),allow_pickle=False) as raw:
                    hist=np.zeros(7,int)
                    for r in rows:
                        low=raw[r["case_id"]][:,1]<-.05
                        hist[:6]+=low[:6].astype(int)
                        hist[6]+=low[6:].sum()
                check(sum(hist)==surface["stats"]["all"]["hands5"],"hand timestamp counts")
                entry["hand5"]=hist.tolist()
                if tag=="novel":
                    source=base/role/tag/"salute_diagnostic.json"
                    info=load_json(source)
                    check(info["source"]==surface["source"], "changed salute evidence")
                    entry["closest_cm"]={rig:float(np.median([d[rig]["near_cm"]
                        for d in info["cases"].values()])) for rig in ("normalized","native")}
                if tag!="turns":
                    ref,_=verify_inputs("r7_"+role.split("_")[1],tag,trial,rows,past)
                    if tag=="novel":
                        tests=[r for r in rows if r["action"]!="salute"]
                    else:
                        tests=[r for r in rows if r["condition"]=="express"
                               and r["action"].endswith(("_l","_r"))]
                    entry["paired"]=subset_delta(tests,ref["scores"]["normalized"],
                                                doc["scores"]["normalized"])
            obj[tag]=entry
        results[role]=obj
        print(role,"spread",obj["novel"]["spread_cm"],"early hand",obj["primary"].get("hand5"))
    write(base/"diagnostics.json",dict(variants=results,comparison=sha256(base/"comparison.json"),
                                        source=sha256(Path(__file__))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("trial",choices=("http","centered"))
    run(parser.parse_args().trial)
