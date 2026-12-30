"""Additional diagnostics. Retain the frozen scores, annotate proxies and loss cases."""
import argparse
from collections import defaultdict, Counter
from pathlib import Path

import numpy as np

from round1.codec import check, decode201, read_npz, sha256
from round3.protocol import PACK, load_json, write
from round4.baselines import datasets
from round5.clean import digest
from .data import records,parent
from .compare import ROLES, verify_inputs, see, multi
from .data import root
from round7.exposure import describe
from round7.protocol import cadence
from round7.audit import targeted,issues,drift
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
    return dict(salute="supervised in R8",delta=sha256(root()/"delta/manifest.json"),
                clap={k:describe(v) for k,v in obj.items()},phrases=len(prompts),novel_overlap=len(overlap),
                train_count=len(rows),language_sha=meta["language"])


def activity(rows,data,role,trial):
    """Only landmark proxies. Do not infer support forces or torso mass."""
    out={}
    motions=folder(role,"turns",trial)/"motions"
    for r in rows:
        if not r.get("standing"):
            continue
        cid=r["case_id"]
        path=motions/(cid+".npz")
        check(sha256(path)==data["sha256"][cid],"unexpected standing clip")
        z=read_npz(path)
        j=decode201(np.concatenate((z["past"][-1:],z["native"])),z["rest"])["joints"].astype(float)
        xz=j[:,:,[0,2]]
        def radius(a):
            return 100.*float(np.linalg.norm(a[1:]-a[:1],axis=-1).max())
        foot=xz[:,[7,8,10,11]]
        tip=np.linalg.norm(foot[1:]-foot[:1],axis=-1)
        low=j[:,[7,8,10,11],1]<.095
        near=low[1:]&low[:-1]
        step=np.linalg.norm(np.diff(foot,axis=0),axis=-1)*30.
        out[cid]=dict(hip_cm=radius(xz[:,0]),trunk_cm=radius(xz[:,9]-xz[:,0]),
                 wrist_cm=radius(xz[:,21]-xz[:,17]),foot_cm=100.*float(tip.max()),
                 low_speed_cm_s=100.*float(np.quantile(step[near],.95)) if near.any() else None,
                 low_pairs=int(near.sum()))
    check(len(out)==16,"standing chain coverage")
    def reduce(key):
        values=[row[key] for row in out.values() if row[key] is not None]
        return np.percentile(values,[50,95,100]).tolist() if values else None
    return dict(n=len(out),cases=out,values={key:reduce(key) for key in next(iter(out.values()))})


def absolute(tag,rows,scores,mesh,directory):
    """Separate persistent deep contacts from inherited entry frames."""
    r=[q for q in rows if q["action"] in ("rise","stand") or q.get("condition")=="rise"]
    stats={}
    if r:
        y=np.array([scores[q["case_id"]]["yaw_max_deg"] for q in r])
        stats=dict(rises=len(y),over90=int((y>90.).sum()),yaw=np.percentile(y,[50,95,100]).tolist(),
            yaw_end=np.percentile([abs(scores[q["case_id"]]["yaw_deg"]) for q in r],[50,95,100]).tolist(),
            wrist=sum(scores[q["case_id"]]["wrist_min_m"]<-.05 for q in r),
            fast=sum(scores[q["case_id"]]["angular_peak"]>740 for q in r))
    with np.load(directory/(tag+".npz"),allow_pickle=False) as d:
        def counts(key):
            a=d[key][:,1]
            return np.array([(a[:6]<-.05).sum(),(a[6:]<-.05).sum(),(a<-.1).sum()])
        v=sum(counts(q["case_id"]) for q in rows)
    check(int(v[:2].sum())==mesh["stats"]["all"]["hands5"],"palm breakdown")
    return dict(**stats,hand_entry=int(v[0]),hand_later=int(v[1]),hand10=int(v[2]))


def audit(role,trial,roster,past):
    result={}
    for tag,rows in roster.items():
        data,mesh=verify_inputs(role,tag,trial,rows,past)
        S=data["scores"]["normalized"]
        N=data["scores"]["native"]
        plate=dict(both=sum(s["continuous_success"] and N[k]["continuous_success"] for k,s in S.items()),
                   differ=sum(s["continuous_success"]!=N[k]["continuous_success"] for k,s in S.items()),
                   tests=len(rows),source=mesh["source"])
        mpath=(parent()/"http" if not role.startswith("r8_") else root()/trial)/role/"surface"
        plate["motion"]=absolute(tag,rows,S,mesh,mpath)
        if tag=="turns":
            plate["standing"]=activity(rows,data,role,trial)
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
