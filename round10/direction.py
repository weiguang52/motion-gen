"""Explain formal near-face and upward-point results on the exported display rig."""
from functools import lru_cache

import numpy as np

from round1.codec import check, decode201, read_npz, sha256
from round3.metrics import norm, range90, smooth, span
from .bridge import roster
from .measures import archive
from .surface import folder
from .breakdown import salute


def angle_evidence(arm):
    checks=(arm[:,0]>.18,arm[:,1]>.16,norm(arm)>.39)
    flight=span(np.logical_and.reduce(checks))
    displacement=float(norm(range90(arm)))
    reason=[k for k,v in zip(("side","height","distance"),checks,strict=True) if span(v)<9]
    if displacement < .12:
        reason.append("motion")
    if not reason and flight<9:
        reason.append("timing")
    return dict(reason="+".join(reason) or "hit",above_cm=float(arm[:,1].max()*100),
                outer_cm=float(arm[:,0].max()*100),aligned=int(flight),moved_cm=displacement*100)


def training_angles():
    """Descriptive cross-check on real unreflected pointing clips, not a test score."""
    import re
    from .bank import verified
    from .curation import arms
    from round3.protocol import PACK
    rest=np.load(PACK/"rest.npy",allow_pickle=False)
    items=[]
    for row,x,m in verified()[0]:
        if row["reflected"] or not str(row["key"]).startswith("point_"):
            continue
        s=int(row["key"].endswith("_r"))
        w=arms(x,m,rest)[0][:,s].copy()
        w[:,0]*=1-2*s
        a,b=row["core"]
        tag=any(re.search(r"\b(?:diagon\w*|upward\w*|up|above|overhead|high)\b",v,re.I)
                for v in row["forms"])
        items.append(dict(angle_evidence(w),up=tag,central=float(np.median(w[a:b,1])*100)))
    return dict(n=len(items), high=sum(v["reason"]=="hit" for v in items),
                upward=sum(v["up"] for v in items),peak=float(np.median([v["above_cm"] for v in items])),
                center=float(np.median([v["central"] for v in items])))


@lru_cache(maxsize=1)
def tasks():
    return roster()["novel"]


def diagnose(role):
    answers=archive(role,"novel")
    directory=folder(role,"novel")/"motions"
    out={"diagonal":[],"salute":[]}
    for r in tasks():
        name=r["action"]
        if name not in out:
            continue
        cid=r["case_id"]
        path=directory/(cid+".npz")
        check(sha256(path)==answers["sha256"][cid],"motion changed")
        z=read_npz(path)
        if name=="salute":
            result=salute(z["native"],z["rest"])
        else:
            x=decode201(z["native"],z["rest"])
            j=x["joints"].astype(float)
            q=x["pose_mats"].astype(float)
            basis=q[:,0]@q[:,3]@q[:,6]@q[:,9]
            h=smooth((j-j[:,9:10])@basis)
            result=angle_evidence(h[:,20]-h[:,16])
        score=answers["scores"]["native"][cid]
        check((result["reason"]=="hit")==bool(score["action_ok"]),"different pose test")
        out[name].append(dict(result,n=r["future_frames"],ok=score["continuous_success"]))
    return out


def show(role):
    report=diagnose(role)
    out={}
    for key,name in (("diagonal","左手斜上指"),("salute","敬礼")):
        cases=report[key]
        check(len(cases)==32,"missing novel actions")
        for t in (90,180):
            rows=[r for r in cases if r["n"]==t]
            check(len(rows)==16,"duration mismatch")
            out[f"{name} · {t//30} 秒显示 / 16"]=sum(int(r["ok"]) for r in rows)
        if key=="diagonal":
            out["斜指 · 抬高时间不足 / 32"]=sum("height" in r["reason"] for r in cases)
            out["斜指 · 最高 / 最外 cm"]=" / ".join(f'{np.median([v[x] for v in cases]):.1f}' for x in ("above_cm","outer_cm"))
        else:
            out["敬礼 · 近脸时间不足 / 32"]=sum("distance" in r["reason"] for r in cases)
    return out
