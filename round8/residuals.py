"""After-the-fact diagnostics only. Do not use these labels during sampling or selection."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from round1.codec import check,read_npz,sha256,decode201
from round3.metrics import smooth, norm, range90, span
from round3.protocol import bins,load_json,write
from round4.baselines import datasets
from round5.diagnose import inspect
from round5.rig import rebase
from .data import root
from .compare import ROLES


def explain(x,rig,key):
    evidence=inspect(x,0,rig,key)
    if not key.startswith("point_"):
        return evidence
    data=decode201(x,rig)
    j,q=[data[name].astype(float) for name in ("joints","pose_mats")]
    chest=q[:,0]@q[:,3]@q[:,6]@q[:,9]
    p=smooth((j-j[:,9:10])@chest)
    arm=p[:,20:22]-p[:,16:18]
    i=int(key.endswith("_r"))
    travel=float(norm(range90(arm[:,i])))
    side=arm[:,:,0]*np.array([1.,-1.])
    xz=side[:,i]
    extension=norm(arm[:,i])
    height=arm[:,i,1]
    margin=xz-side[:,1-i]
    gates=dict(lateral=xz>.275,reach=extension>.385,height=(height>-.205)&(height<.32),
               separation=margin>.11)
    good=np.logical_and.reduce(list(gates.values()))
    length=int(span(good))
    check((travel>=.085 and length>=9)==evidence["raw"],"point proxy mismatch")
    weak=[k for k,v in gates.items() if span(v)<9]
    if travel<.085:
        weak.append("travel")
    if length<9 and not weak:
        weak.append("coordination")
    evidence.update(travel_cm=travel*100,extent_cm=float(xz.max()*100),reach_cm=float(extension.max()*100),
                    eligible_frames=length,weak=weak)
    if weak:
        evidence["reason"]="+".join(weak)
    return evidence


def run(trial,raw):
    base=root()/trial
    sets,past=datasets()
    results={}
    for role in ROLES[-2:]:
        seed=role.split("_")[1]
        path=root()/seed/("raw" if trial=="http" else trial)
        for tag in ("primary","swap"):
            if raw:
                source=load_json(path/"raw.json")[tag]
                meta=load_json(path/tag/"complete.json")
            else:
                folder=base/role/tag
                meta=load_json(folder/"serialized.json")
                source=meta["scores"]["normalized"]
            missed={}
            tally=Counter()
            for i,(h,n,rows) in enumerate(bins(sets[tag],10)):
                if not h:
                    continue
                if raw:
                    f=path/tag/f"pack_{i:03}.npz"
                    check(sha256(f)==meta["files"][f.name],"bad raw")
                    archive=read_npz(f)
                for j,r in enumerate(rows):
                    k=r["case_id"]
                    action=r["action"]
                    if not action.endswith(("_l","_r")) or source[k]["continuous_success"]:
                        continue
                    rig=past[r["prefix_id"]]["rest_joints"]
                    if raw:
                        check(k==archive["ids"][j],"bad order")
                        x=archive["result"][j,h:]
                    else:
                        f=folder/"motions"/(k+".npz")
                        check(sha256(f)==meta["sha256"][k],"bad NPY")
                        v=read_npz(f)
                        x=rebase(v["native"],v["rest"],rig)[0]
                    d=explain(x,rig,action)
                    why=("both" if d["raw"] else "opposite") if d["other"] else d["reason"]
                    if d["exact"]:
                        why="pose_or_seam"
                    tally[action+"/"+why]+=1
                    missed[k]=dict(action=action,frames=n,why=why,evidence=d)
            results[role+"/"+tag]=missed
            print(role,tag,dict(tally),flush=True)
    folder=root() if raw else base
    name=trial+"_raw_misses.json" if raw else "http_misses.json"
    write(folder/name,dict(results=results,source=sha256(Path(__file__))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("trial",choices=("http","centered"))
    parser.add_argument("--raw",action="store_true")
    a=parser.parse_args()
    run(a.trial,a.raw)
