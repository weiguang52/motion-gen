"""Use native vertices for contact and per-clip amplitude checks over complete futures."""
from pathlib import Path
import argparse
import numpy as np

from round1.codec import check,read_npz,decode201,sha256
from round3.protocol import load_json,write
from round3.metrics import geodesic
from round8.crossings import material
from .bridge import roster
from .data import root
from .surface import folder
from .measures import ROLES,source,archive
from round9.witness import check_mesh,summary

CASES=(("primary","clap"),("novel","salute"),("novel","drink"),("novel","wipe"),
       ("swap","clap"),("novel","palms"))


def motion(z):
    x=decode201(z["native"],z["rest"])
    j=x["joints"].astype(float)
    q=x["pose_mats"].astype(float)
    body=q[:,0]@q[:,3]@q[:,6]@q[:,9]
    head=q[:,12]@q[:,15]
    wrist=(j[:,21:22]-j[:,17:18])@body
    return dict(wrist_cm=float(100.*np.linalg.norm(wrist[:,0]-wrist[0,0],axis=1).max()),
                wrist_turn=float(geodesic(q[:,21],q[:1,21]).max()),
                hand_peak=float(30.*geodesic(q[1:,16:],q[:-1,16:]).max()),
                head_turn=float(geodesic(head,head[:1]).max()),
                jitter_cm=float(100*np.percentile(np.linalg.norm(np.diff(wrist,2,axis=0),axis=-1),95)))


def run(role):
    controls=material()
    out={}
    rows=roster()
    for tag,action in CASES:
        path=folder(role,tag)
        data=archive(role,tag)
        cases={}
        amplitudes=[]
        label=action if tag!="swap" else "swap_clap"
        for r in rows[tag]:
            if r["action"]!=action:
                continue
            k=r["case_id"]
            f=path/"motions"/(k+".npz")
            check(sha256(f)==data["sha256"][k],"unexpected NPY")
            z=read_npz(f)
            reference=controls["r8_"+role.split("_")[1]][label]["cases"][k] if label in ("salute","clap") else None
            points=reference["indices"] if reference else []
            kind="clap" if action in ("clap","palms") else "salute"
            result=check_mesh(z,kind,points,sweep=True)
            if reference and role.startswith("r8_"):
                hit=[i for i,b in zip(points,reference["cross"]) if b]
                check(points==result["frames"] and hit==result["cross"],"disagreement with R8 triangles")
            cases[k]=result
            amplitudes.append(motion(z))
        stats=summary(cases)
        value={k:np.percentile([v[k] for v in amplitudes],[50,95,100]).tolist() for k in amplitudes[0]}
        out[label]=dict(cases=cases,stats=stats,source=sha256(source(role,tag)),measures=value)
        print("TRIANGLES",role,label,stats,flush=True)
    for k in ("shake","nod"):
        for tag in ("primary","swap"):
            feats=[]
            data=archive(role,tag)
            for r in rows[tag]:
                if r["action"]!=k:continue
                cid=r["case_id"]
                path=folder(role,tag)/"motions"/(cid+".npz")
                check(sha256(path)==data["sha256"][cid],"unexpected head sample")
                feats.append(motion(read_npz(path)))
            out[tag+"_"+k]=dict(n=len(feats),measures={
                f:np.percentile([a[f] for a in feats],[50,95,100]).tolist() for f in feats[0]})
    dest=root()/"contact"
    dest.mkdir(exist_ok=True)
    write(dest/(role+".json"),dict(role=role,results=out,recipe=sha256(Path(__file__)),
            witness=sha256(Path(__file__).resolve().parents[1]/"round9/witness.py")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("roles",nargs="+",choices=ROLES)
    args=p.parse_args()
    for role in args.roles:run(role)
