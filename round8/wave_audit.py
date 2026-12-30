"""Diagnose arm motion in the additional frozen requests. Never used to select checkpoints."""
from collections import Counter
from pathlib import Path

import numpy as np
from round1.codec import check,sha256,read_npz
from round3.protocol import load_json,write
from round5.diagnose import inspect
from round5.rig import rebase
from . import crossed,stability
from .compare import ROLES
from .data import root


def explain(path,rows,past):
    data=load_json(path/"results.json")
    score=data["scores"]["normalized"]
    hits,why=Counter(),Counter()
    sizes=[]
    for r in rows:
        if r["action"] not in ("wave_l","wave_r"):
            continue
        k=r["case_id"]
        f=path/"motions"/(k+".npz")
        check(sha256(f)==data["hashes"][k],"wrong replay")
        m=read_npz(f)
        rig=past[r["prefix_id"]]["rest_joints"]
        x=rebase(m["native"],m["rest"],rig)[0]
        result=inspect(x,0,rig,r["action"])
        ok=score[k]["continuous_success"]
        check(not ok or result["exact"],"detector mismatch")
        if not ok:
            reason=("both" if result["raw"] else "opposite") if result["other"] else result["reason"]
            why["seam_or_pose" if result["exact"] else reason]+=1
        hits[str(r["future_frames"])]+=int(ok)
        sizes.append(result["width"])
    check(sum(hits.values())+sum(why.values())==len(sizes)==128,"wave subset")
    return dict(n=len(sizes),hits=hits,misses=why,width=np.percentile(sizes,[10,50,90]).tolist(),
                source=sha256(path/"results.json"))


def main():
    summaries={}
    for family,src in (("crossed",crossed),("stability",stability)):
        rows,past=src.get_data()
        data={}
        for trial,roles in (("centered",ROLES),("http",ROLES[-2:])):
            for role in roles:
                key=role if trial=="centered" else "initial_"+role
                v=explain(root()/family/trial/role,rows,past)
                print(family,key,v["hits"],v["misses"],round(v["width"][1],2),flush=True)
                data[key]=v
        summaries[family]=data
    write(root()/"wave_audit.json",dict(source=sha256(Path(__file__)),arms=summaries))


def material():
    doc=load_json(root()/"wave_audit.json")
    check(doc["source"]==sha256(Path(__file__)),"changed diagnostic")
    for family,arms in doc["arms"].items():
        for label,row in arms.items():
            trial="http" if label.startswith("initial_") else "centered"
            f=root()/family/trial/label.removeprefix("initial_")/"results.json"
            check(row["source"]==sha256(f),"changed wave result")
    return doc["arms"]


if __name__=="__main__":
    main()
