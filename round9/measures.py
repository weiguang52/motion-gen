"""Score three paired research builds with the same R8 measures and input checks."""
import argparse
from pathlib import Path

import numpy as np
from round1.codec import check,decode201,read_npz,sha256
from round3.protocol import load_json,write
from round4.baselines import PROTOCOL,datasets
from round5.clean import digest
from round5.rig import rebase
from round7.compare import see,multi,pair_ci
from round7.learn import SEEDS
from round7.exposure import describe
from round7.metrics import evaluate
from round8 import compare as control
from round8.audit import absolute
from round8.crossed import sources
from round8.stability import aggregate,delta
from round8.data import parent as r7
from .bridge import roster,fingerprint
from .data import root,parent
from .surface import folder

ROLES=tuple(f"r{v}_{s}" for v in (6,8,9) for s in SEEDS)
PRIMARY=("primary","swap","novel","turns")
EXTRA=("crossed","stability")


def base(role):
    if role.startswith("r9_"):
        return root()/"http"/role
    if role.startswith("r8_"):
        return parent()/"centered"/role
    check(role.startswith("r6_"),"unknown role")
    return r7()/"http"/role


def source(role,tag):
    name="serialized.json" if role.startswith("r9_") or tag in PRIMARY else "results.json"
    return folder(role,tag)/name


def archive(role,tag):
    path=source(role,tag)
    data=load_json(path)
    if path.name=="results.json":
        data["sha256"]=data["hashes"]
    return data


def verify(role,tag,rows,past):
    path=source(role,tag)
    if tag in PRIMARY and not role.startswith("r9_"):
        data,surf=control.verify_inputs(role,tag,"centered",rows,past)
    elif role.startswith("r9_"):
        data=archive(role,tag)
        here=base(role)/"surface"
        surf=load_json(here/(tag+".json"))
        check(surf["sha256"]==sha256(here/(tag+".npz")) and surf["source"]==sha256(path)
              and data["protocol"]==PROTOCOL and data["variant"]==role and data["eval_set"]==digest(rows)
              and surf["hand_error_m"]<2.e-5 and data["fk_max_mm"]<.1,"changed export")
    else:
        data=archive(role,tag)
        entry,plan,fuse=sources("centered",role)
        check(data["role"]==role and data["entry"]==sha256(entry) and
              data["model"]==sha256(plan) and data["fused"]==fuse and data["design"]==digest(rows),
              "different supplemental plan")
        surf=None
    ids={r["case_id"] for r in rows}
    check(ids==set(data["sha256"])==set(data["scores"]["normalized"])==set(data["scores"]["native"])
          and len(ids)==len(rows),"missing responses")
    previous={}
    directory=path.parent/"motions"
    for r in rows:
        k=r["case_id"]
        f=directory/(k+".npz")
        check(sha256(f)==data["sha256"][k],"changed archive")
        if tag=="primary" and role.startswith("r6_"):
            # The original R6 export predates the cadence and display proxy.
            sample=read_npz(f)
            h=past[r["prefix_id"]]
            display=sample["rest"]
            history=rebase(h["hy"],h["rest_joints"],display)[0]
            motion=np.concatenate([history,sample["native"]])
            score=evaluate(motion,r,display,tag)
            check(score["continuous_success"]==data["scores"]["native"][k]["continuous_success"],
                  "legacy display mismatch")
            data["scores"]["native"][k]=score
        if tag not in ("turns","stability") and not role.startswith("r9_"):
            continue
        hist=past[r["prefix_id"]]
        prior=hist["hy"] if r.get("turn",1)==1 else previous[r["chain"]]
        z=read_npz(f)
        expected=rebase(prior,hist["rest_joints"],z["rest"])[0]
        check(len(z["native"])==r["future_frames"] and np.max(np.abs(z["past"]-expected))<1.e-5,
              "wrong request history")
        if tag in ("turns","stability"):
            previous[r["chain"]]=rebase(z["native"][-20:],z["rest"],hist["rest_joints"])[0]
        if role.startswith("r9_"):
            # Independent normalized FK re-score from the captured NPY.
            category={"crossed":"primary","stability":"turns"}.get(tag,tag)
            native=z["native"]
            norm=rebase(native,z["rest"],hist["rest_joints"])[0]
            rescored=evaluate(np.concatenate([prior,norm]),r,hist["rest_joints"],category)
            stored=data["scores"]["normalized"][k]
            check(all(rescored[t]==stored[t] for t in ("success","continuous_success","seam_ok")),
                  "independent export mismatch")
            check(fingerprint(prior)==data["mesh"][k]["input_hash"],"wrong chain hash")
    return data,surf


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



def score_rows(tag,rows,table,mesh):
    def count(q):
        return sum(int(table[r["case_id"]]["continuous_success"]) for r in q)
    side=[r for r in rows if r["action"].endswith(("_l","_r"))]
    ordinary=[r for r in rows if r.get("condition","express")=="express"]
    out=dict(total=len(rows),passed=count(rows),seams=sum(s["seam_ok"] for s in table.values()),
             fast=sum(s["angular_peak"]>740 for s in table.values()),
             side=count(side),side_n=len(side),expression=count(ordinary),
             by_action={k:see([r for r in rows if r["action"]==k],table)
                      for k in sorted({a["action"] for a in rows})})
    if tag in ("primary","swap"):
        for k in ("express","hold","rise"):
            out[k]=see([r for r in rows if r["condition"]==k],table)
        out["cadence"]=describe([table[r["case_id"]]["clap"] for r in rows if r["action"]=="clap"])
    if tag=="novel":
        out["exclude_salute"]=count([r for r in rows if r["action"]!="salute"])
    if tag=="turns":
        out["chains"]=multi(rows,table,mesh)
    if tag=="stability":
        out["stress"]=aggregate(rows,table)
    return out


def measure(role,all_rows,past):
    if not role.startswith("r9_"):
        raw,timing=control.locked_output(role,"centered")
        bypass=dict(n=160,equal=raw["primary"]["bitwise"],semantic=raw["primary"]["no_history"])
    else:
        directory=root()/"bypass"/role.split("_")[1]
        meta=load_json(directory/"summary.json")
        identity=load_json(base(role)/"identity.json")
        check(identity["adapter"]==meta["model"] and identity["code"]==meta["code"] and
              identity["lock"]==sha256(root()/"selection.json"),"different offline model")
        for f,expected in meta["hashes"].items():
            check(sha256(directory/f)==expected,"changed bypass")
        bypass={k:meta[k] for k in ("n","equal","semantic")}
    out=dict(bypass=bypass,groups={})
    for tag,rows in all_rows.items():
        d,surf=verify(role,tag,rows,past)
        z=dict(sha256=sha256(source(role,tag)))
        for name in ("normalized","native"):
            z[name]=score_rows(tag,rows,d["scores"][name],d.get("mesh"))
        if surf:
            z["mesh"]=surf["stats"]["all"]
            z["absolute"]=absolute(tag,rows,d["scores"]["normalized"],surf,base(role)/"surface")
        if tag=="turns":
            z["standing"]=activity(rows,d,role,"http")
        out["groups"][tag]=z
        print("SCORED",role,tag,z["normalized"]["passed"],z["native"]["passed"],flush=True)
    return out


def contrast(rows,tag,old,new):
    a,b=[archive(k,tag)["scores"]["normalized"] for k in (old,new)]
    def compare(series):
        u,v=[np.asarray([int(d[r["case_id"]]["continuous_success"]) for r in series]) for d in (a,b)]
        return dict(before=int(u.sum()),after=int(v.sum()),n=len(u),
                    gain=int((v>u).sum()),loss=int((u>v).sum()))
    if tag=="stability":
        x,y=[aggregate(rows,s) for s in (a,b)]
        return delta(x["per_seed"],y["per_seed"])
    if tag in ("primary","swap"):
        full=[r for r in rows if r["condition"]=="express"]
        side=[r for r in full if r["action"].endswith(("_l","_r"))]
        return dict(expression=compare(full),uncertainty=pair_ci(full,a,b,None),side=compare(side))
    return dict(overall=compare(rows),uncertainty=pair_ci(rows,a,b,None))


def run(roles):
    cases=roster()
    _,past=datasets()
    for role in roles:
        val=measure(role,cases,past)
        write(root()/(role+".json"),val)


def finish():
    cases=roster()
    items={}
    for role in ROLES:
        row=load_json(root()/(role+".json"))
        for tag in cases:
            check(row["groups"][tag]["sha256"]==sha256(source(role,tag)),"changed review input")
        items[role]=row
    comparisons={}
    for k in ROLES[-2:]:
        comparisons[k]={v:{tag:contrast(cases[tag],tag,v+k[2:],k)
                       for tag in ("primary","swap","crossed","stability")} for v in ("r6","r8")}
    write(root()/"comparison.json",dict(roles=items,changes=comparisons,
          code=sha256(Path(__file__)),selection=sha256(root()/"selection.json")))
    print("SIX_WAY_OK",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("roles",nargs="*")
    a=p.parse_args()
    check(set(a.roles)<=set(ROLES),"unexpected role")
    if a.roles:
        run(a.roles)
    else:
        finish()
