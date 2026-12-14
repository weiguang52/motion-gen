"""Run the same developer roster with frozen R8 and a train-only arm residual."""
import argparse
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
from .pilot import scores


@torch.no_grad()
def run(seed,stages,legacy=False):
    tag,adjust='dev',True
    init()
    rows,past=roster()
    check(len(rows)==264 and tag.isidentifier(),"invalid pilot")
    ref=load_json(parent()/"prior_dev"/f"episode_{seed}"/"scores.json")
    check(ref["digest"]==digest(rows),"history changed")
    engine=Single(rows,seed,"episode")
    try:
        if adjust:
            if legacy:
                from round9.shape import Correction,identity
            else:
                from .clearance import Correction,identity
            engine.ad.fingers=Correction().cuda().eval()
            engine.meta["shape"]=identity()
        for stage in stages:
            check(stage.isidentifier(),"unsafe stage")
            from .learn import weights
            engine.ad.flow,engine.ad.record=weights(seed,"cuda",stage)
            engine.meta["adapter"]=engine.ad.record["sha256"]
            stamp=stage if legacy else "safe_"+stage
            folder=root()/tag/f"{stamp}_{seed}"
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
    p.add_argument("--legacy",action="store_true",help="R9 geometry only, for diagnosis")
    a=p.parse_args()
    run(a.seed,a.stages,a.legacy)
