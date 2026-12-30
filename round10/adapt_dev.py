"""Run the same developer roster with frozen R8 and a train-only arm residual."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from round1.codec import check,sha256
from round3.protocol import write,load_json
from round4.baselines import init
from round5.clean import digest
from round7.learn import SEEDS
from round7.exposure import describe
from round7.metrics import evaluate
from round8.pilot import roster
from round8.center import Single
from .sources import root, eighth as parent


def scores(doc):
    by=Counter()
    for v in doc["cases"].values():
        r=v["row"]
        ok=int(v["proxy"]["continuous_success"])
        by["passed"]+=ok
        by[r["action"]]+=ok
        by["seams"]+=int(v["proxy"]["seam_ok"])
        if r["action"].endswith(("_l","_r")):
            by["side"]+=ok
        if r["future_frames"]==75 and r["action"].startswith("wave_"):
            by["short"]+=ok
    by["repeat"]=doc["claps"]["repeat"]
    return by


@torch.no_grad()
def run(seed,stages,tag,adjust):
    init()
    rows,past=roster()
    check(len(rows)==264 and tag.isidentifier(),"invalid pilot")
    ref=load_json(parent()/"prior_dev"/f"episode_{seed}"/"scores.json")
    check(ref["digest"]==digest(rows),"history changed")
    engine=Single(rows,seed,"episode")
    try:
        if adjust:
            from round9.shape import Correction,identity
            engine.ad.fingers=Correction().cuda().eval()
            engine.meta["shape"]=identity()
        for stage in stages:
            check(stage.isidentifier(),"unsafe stage")
            if stage=="r8":
                check(len(stages)==1,"separate original only")
            else:
                from .adapt import weights
                engine.ad.flow,engine.ad.record=weights(seed,"cuda",stage)
                engine.meta["adapter"]=engine.ad.record["sha256"]
            folder=root()/tag/f"{stage}_{seed}"
            folder.mkdir(exist_ok=False,parents=True)
            cases={}
            clips=[]
            for n in (75,90,180):
                work=[r for r in rows if r["future_frames"]==n]
                for i in range(0,len(work),11):
                    batch=work[i:i+11]
                    data=engine.draw(batch,past,20,n).cpu().numpy()
                    for r,x in zip(batch,data):
                        history=past[r["prefix_id"]]
                        check(np.array_equal(x[:20],history["hy"]),"history changed")
                        cat="novel" if r["action"]=="salute" else "primary"
                        score=evaluate(x,r,history["rest_joints"],cat)
                        cases[r["case_id"]]=dict(row=r,proxy=score)
                        if r["action"]=="clap":
                            clips.append(score["clap"])
                    np.savez(folder/f"part_{n}_{i}.npz",motion=data,ids=np.array([r["case_id"] for r in batch]))
                print("PILOT",tag,seed,stage,n,len(cases),flush=True)
            doc=dict(meta=dict(engine.meta),probe=sha256(Path(__file__)),digest=digest(rows),
                     cases=cases,claps=describe(clips))
            write(folder/"scores.json",doc)
            print("DEV",tag,seed,stage,dict(scores(doc)),doc["claps"],flush=True)
    finally:
        engine.ad.remove()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--stages",nargs="+",required=True)
    p.add_argument("--tag",default="pilot")
    p.add_argument("--adjust",action="store_true")
    a=p.parse_args()
    run(a.seed,a.stages,a.tag,a.adjust)
