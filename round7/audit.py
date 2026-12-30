"""Additional diagnostics. Retain the frozen scores, annotate proxies and loss cases."""
import argparse
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

from round1.codec import check, decode201, read_npz, sha256
from round3.protocol import PACK, load_json, write
from round4.baselines import datasets
from round5.clean import digest
from .bank import records
from .compare import ROLES, verify_inputs, see, multi
from .data import root
from .exposure import describe
from .protocol import cadence
from .surface import groups, folder


def real_stats():
    rows,prompts,_,meta=records()
    study=np.load(PACK/"rest.npy",allow_pickle=False)
    obj=defaultdict(list)
    for sid,local,mask,phrases,origin,key in rows:
        if key!="clap":
            continue
        x=np.zeros((len(local),201),np.float32)
        x[:,3:135]=np.tile([1.,0.,0.,1.,0.,0.],22)
        use=np.repeat(mask.astype(bool),6)
        x[:,75:135]=np.where(use,local,x[:,75:135])
        c=decode201(x,study)
        r=cadence(c["joints"],c["pose_mats"])
        obj[origin].append(r)
    check(len(obj["real"])==87 and len(obj["paired"])==24,"clap set")
    novel={r["prompt"] for r in groups()["novel"]}
    overlap=novel.intersection(prompts)
    check(not overlap,"exact extension phrase reused")
    return dict(clap={k:describe(v) for k,v in obj.items()},phrases=len(prompts),novel_overlap=len(overlap),
                train_count=len(rows),language_sha=meta["language"])


def targeted(rows,S):
    result={}
    for key in sorted({r["action"] for r in rows}):
        group=[r for r in rows if r["action"]==key]
        sub={}
        for n in (0,90,180):
            g=[S[r["case_id"]] for r in group if not n or r["future_frames"]==n]
            if not g:
                continue
            def count(field):
                return sum(int(x.get(field,0)) for x in g)
            sub[str(n)]=dict(n=len(g),ok=count("continuous_success"),proxy=count("action_ok"),
                low=count("floor"),opposite=count("wrong_only"),both=count("both_sides"),
                seams=count("seam_ok"),over740=sum(x["angular_peak"]>740 for x in g))
        result[key]=sub
    return result


def issues(rows,S):
    failures={}
    for row in rows:
        k=row["case_id"]
        s=S[k]
        reasons=[]
        if not s["seam_ok"]:
            reasons.append("seam")
        if not s["continuous_success"]:
            if row["action"] in ("rise","stand"):
                reasons.append("transition")
            elif row["action"]=="still":
                reasons.append("quiet")
            else:
                if not s["action_ok"]:
                    reasons.append("gesture")
                if s.get("both_sides") or s.get("wrong_only"):
                    reasons.append("side")
                if not s.get("stand",s["floor"]):
                    reasons.append("state")
        if s["angular_peak"]>740:
            reasons.append("fast")
        if s["wrist_low_frames"]:
            reasons.append("wrist")
        if reasons or not s["continuous_success"]:
            failures[k]=reasons or ["other"]
    return failures


def drift(rows,S):
    """Do not confuse the necessary approach to standing with drift while gesturing."""
    def series(items):
        return dict(n=len(items),retained=sum(s.get("stand",s["floor"]) for s in items),
            xz_end_cm=np.percentile([s["xz_end_m"]*100 for s in items],[50,95,100]).tolist(),
            xz_max_cm=np.percentile([s["xz_max_m"]*100 for s in items],[50,95,100]).tolist(),
            yaw_deg=np.percentile([s["yaw_max_deg"] for s in items],[50,95,100]).tolist(),
            over90=sum(s["yaw_max_deg"]>90 for s in items))
    return {state:series([S[r["case_id"]] for r in rows if (
        "standing" if r.get("standing") else "rising" if r["action"]=="rise" else "sitting"
    )==state]) for state in ("standing","sitting","rising")}


def audit(role,trial,roster,past):
    result={}
    for tag,rows in roster.items():
        data,mesh=verify_inputs(role,tag,trial,rows,past)
        S=data["scores"]["normalized"]
        N=data["scores"]["native"]
        plate=dict(both=sum(s["continuous_success"] and N[k]["continuous_success"] for k,s in S.items()),
                   differ=sum(s["continuous_success"]!=N[k]["continuous_success"] for k,s in S.items()),
                   tests=len(rows),source=mesh["source"])
        if tag=="turns":
            for name,src in (("normalized",S),("native",N)):
                plate[name]=dict(turns=multi(rows,src,data["mesh"]),drift=drift(rows,src),
                                 exceptions=issues(rows,src))
        else:
            items=[r for r in rows if r.get("condition","express")=="express"]
            for name,src in (("normalized",S),("native",N)):
                plate[name]=dict(actions=targeted(items,src),all=see(rows,src),express=see(items,src),
                                 exceptions=issues(rows,src))
            if tag!="novel":
                rises=[r for r in rows if r["condition"]=="rise"]
                plate["native"]["rise"]=see(rises,N)
                clap=[S[r["case_id"]]["clap"] for r in items if r["action"]=="clap"]
                plate["single_period"]=sum(1 for r in clap if r["intervals_s"] and
                    all(abs(dt-32/30.)<=1/30.+1.e-6 for dt in r["intervals_s"]))
        result[tag]=plate
    return result

def current(trial):
    root_dir=root()/trial
    past=datasets()[1]
    roster=groups()
    info=real_stats()
    print("REFERENCE",info,flush=True)
    details={}
    for role in ROLES:
        details[role]=audit(role,trial,roster,past)
        d=details[role]
        print("AUDIT",role,d["novel"]["native"]["express"]["passed"],
              {k:v["0"]["ok"] for k,v in d["primary"]["normalized"]["actions"].items()},
              d["turns"]["normalized"]["drift"],flush=True)
    p=root_dir/"audit.json"
    write(p,dict(train=info,protocol=digest(roster),details=details,
                 comparison=sha256(root_dir/"comparison.json")))
    print("AUDIT_SHA",sha256(p))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trial",default="http")
    current(p.parse_args().trial)
