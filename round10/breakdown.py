"""Read-only diagnostics on frozen exports. Thresholds are those of the original scorers."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from round1.codec import check,decode201,read_npz,sha256
from round3.metrics import norm,range90,smooth,span
from round3.protocol import load_json,write
from round4.baselines import datasets
from round5.rig import rebase
from round8.residuals import explain
from .bridge import roster
from .measures import ROLES,archive,source
from .surface import folder
from .data import root


def salute(x,rest):
    c=decode201(x,rest)
    j,q=[c[k].astype(float) for k in ("joints","pose_mats")]
    basis=q[:,0]@q[:,3]@q[:,6]@q[:,9]
    p=smooth((j-j[:,9:10])@basis)
    side=p[:,21]-p[:,15]
    moved=float(norm(range90(p[:,21]-p[:,17])))
    gates=dict(right=side[:,0]<-.025,distance=norm(side)<.235,height=side[:,1]>-.11)
    length=int(span(np.logical_and.reduce(list(gates.values()))))
    near=float(np.min(np.lib.stride_tricks.sliding_window_view(norm(side),7).max(1)))
    reasons=[k for k,b in gates.items() if span(b)<7]
    if moved<.12:reasons.append("motion")
    if length<7 and not reasons:reasons.append("coordination")
    return dict(eligible=length,near_cm=near*100.,moved_cm=moved*100.,
                reason="+".join(reasons) if reasons else "hit",raw=length>=7 and moved>=.12)


def summarize(vals):
    z=np.asarray(vals,dtype=float)
    return np.round(np.percentile(z,[10,50,90]),3).tolist() if z.size else None


def summarize_hits(items):
    reasons=Counter(v["reason"] for v in items if not v["ok"])
    widths=summarize([v["width"] for v in items if "width" in v])
    return dict(n=len(items),passed=sum(v["ok"] for v in items),
                errors=dict(reasons),width=widths)


def inspect(tag,role,rows,past):
    doc=archive(role,tag)
    d=folder(role,tag)
    groups=defaultdict(list)
    values={}
    for r in rows:
        k=r["case_id"]
        action=r["action"]
        face=action=="salute"
        if not (action.endswith(("_r","_l")) or face or action in ("nod","shake")):
            continue
        f=d/"motions"/(k+".npz")
        check(sha256(f)==doc["sha256"][k],"mismatched input file")
        z=read_npz(f)
        rest=past[r["prefix_id"]]["rest_joints"]
        study=rebase(z["native"],z["rest"],rest)[0]
        by={}
        for view,x,rig in [("normalized",study,rest),("native",z["native"],z["rest"])]:
            if view=="native" and not face:continue
            score=doc["scores"][view][k]
            item=salute(x,rig) if face else explain(x,rig,action)
            success=bool(score["continuous_success"])
            exact=item.get("exact",item["raw"])
            check(not success or exact,"impossible evidence")
            if exact:
                reason="hit" if success else "seam_or_pose"
            elif item.get("other"):
                reason="both" if item["raw"] else "opposite"
            else:
                reason=item["reason"]
            v=dict(ok=success,reason=reason)
            for field in ("width","pitch","yaw","near_cm","eligible","moved_cm","travel_cm","eligible_frames"):
                if field in item:v[field]=float(item[field])
            groups[(view,action)].append(v)
            by[view]=v
        values[k]=dict(action=action,frames=r["future_frames"],**by)
    info={}
    for (view,key),items in groups.items():
        v=summarize_hits(items)
        if key=="salute":v["near_cm"]=summarize([i["near_cm"] for i in items])
        if key in ("shake","nod"):
            v.update({f:summarize([i[f] for i in items]) for f in ("pitch","yaw")})
        info[view+"_"+key]=v
    for key in ("wave","point"):
        arms=[v for v in values.values() if v["action"].startswith(key+"_")]
        if not arms:continue
        for n in sorted({a["frames"] for a in arms}):
            info[key+"_"+str(n)]=summarize_hits([a["normalized"] for a in arms if a["frames"]==n])
    return dict(info=info,items=values,source=sha256(source(role,tag)))


def untouched(role,rows,tag):
    older="r8_"+role.split("_")[1]
    docs=[archive(v,tag) for v in (older,role)]
    versions=[folder(v,tag)/"motions" for v in (older,role)]
    out={}
    for kind in ("hold","rise","express"):
        bits=0
        maxima=[]
        for r in rows:
            if r["condition"]!=kind:continue
            k=r["case_id"]
            files=[path/(k+".npz") for path in versions]
            check(all(sha256(f)==doc["sha256"][k] for f,doc in zip(files,docs)),"unpaired raw check")
            a,b=[read_npz(f) for f in files]
            check(np.array_equal(a["rest"],b["rest"]) and np.array_equal(a["past"],b["past"]),
                  "unpaired incoming history")
            bits+=int(np.array_equal(a["native"],b["native"]))
            maxima.append(float(np.max(np.abs(a["native"]-b["native"]))))
        check(len(maxima)==200,"expected 200 samples")
        out[kind]=dict(exact=bits,n=len(maxima),max_delta=max(maxima))
    return out


def run(roles):
    cases=roster()
    _,past=datasets()
    dest=root()/"breakdown"
    dest.mkdir(exist_ok=True)
    for role in roles:
        study={}
        observed={}
        for tag,rows in cases.items():
            study[tag]=inspect(tag,role,rows,past)
            if tag in ("primary","swap") and role.startswith(("r9_", "r10_")):
                observed[tag]=untouched(role,rows,tag)
        result=dict(groups=study,unchanged=observed,code=sha256(Path(__file__)))
        write(dest/(role+".json"),result)
        print("DIAGNOSTICS",role,study["stability"]["info"]["wave_75"],
              study["novel"]["info"]["native_salute"],observed,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("roles",nargs="+",choices=ROLES)
    run(p.parse_args().roles)
