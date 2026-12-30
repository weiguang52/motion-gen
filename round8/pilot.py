"""Two development histories, distinct prompts/noises. Never mixed into frozen scores."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import torch

from round3.metrics import posture
from round1.codec import check,sha256,decode201,read_npz
from round3.protocol import PACK,write
from round4.baselines import init
from round5.clean import digest
from round5.diagnose import inspect
from round7.metrics import evaluate
from round7.protocol import cadence
from round7.exposure import describe
from .data import root,links
from .sample import Single

ACTIONS={"shake":"shakes their head from side to side to disagree",
         "nod":"nods their head gently up and down",
         "wave_r":"waves the right hand back and forth in greeting",
         "wave_l":"waves the left hand back and forth in greeting",
         "point_l":"uses their left arm to point to the left",
         "point_r":"uses their right arm to point to the right",
         "clap":"claps their hands several times",
         "open":"extends both arms wide to the sides",
         "arms":"folds their arms across the chest",
         "shrug":"shrugs both shoulders",
         "salute":"raises their right hand in a salute"}


def roster():
    # Source histories from the training side for development only. Do not
    # tune against the eight frozen groups or their actors.
    manifest,held,_=links()
    candidates={}
    rest=np.load(PACK/"rest.npy",allow_pickle=False)
    for row in sorted(manifest["records"],key=lambda r:r["id"]):
        if row["pool"]!="low" or row["frames"]<20 or row["group"] in candidates:
            continue
        f=PACK/"features"/(row["id"]+".npz")
        check(sha256(f)==row["sha256"] and not {row["group"],row["actor"]} & held,
              "bad development split")
        v=read_npz(f)["hy"]
        c=decode201(v,rest)
        valid=posture(c["joints"])[0]
        ends=np.where(np.convolve(valid.astype(int),np.ones(20),"valid")==20)[0]
        if len(ends):
            start=ends[len(ends)//2]
            candidates[row["group"]]=(row["id"],dict(hy=v[start:start+20],
                joints=c["joints"][start:start+20],rest_joints=rest))
        if len(candidates)==2:break
    check(len(candidates)==2,"no separate development observations")
    past=dict(candidates.values())
    rows=[]
    for n in (75,90,180):
        for pid in sorted(past):
            for key,prompt in ACTIONS.items():
                for seed in (1321,2279,3583,4603):
                    rows.append(dict(prompt="A person "+prompt+".",condition="express",
                             action=key,prefix_id=pid,future_frames=n,seed=seed,
                             case_id=f"{pid}-{key}-{n}-{seed}"))
    return rows,past


@torch.no_grad()
def run(seed,stage,tag):
    init()
    rows,past=roster()
    folder=root()/tag/f"{stage}_{seed}"
    check(tag.isidentifier() and not folder.exists(),"new pilot folder required")
    engine=Single(rows,seed,stage)
    try:
        folder.mkdir(parents=True)
        cases={}
        clips=[]
        for n in (75,90,180):
            work=[r for r in rows if r["future_frames"]==n]
            stats,reason=Counter(),Counter()
            for i in range(0,len(work),11):
                batch=work[i:i+11]
                z=engine.draw(batch,past,20,n).cpu().numpy()
                for r,x,a in zip(batch,z,engine.coverage.cpu().numpy()):
                    pid=r["prefix_id"]
                    rig=past[pid]["rest_joints"]
                    check(np.array_equal(x[:20],past[pid]["hy"]),"history changed")
                    key=r["action"]
                    proxy=evaluate(x,r,rig,"novel" if key=="salute" else "primary")
                    stat=inspect(x,20,rig,key) if key!="salute" else {}
                    passed=bool(proxy["continuous_success"])
                    stats[key]+=int(passed)
                    if not passed:reason[key+"_"+stat.get("reason","miss")]+=1
                    cases[r["case_id"]]=dict(row=r,proxy=proxy,evidence=stat,
                                         confidence=a.tolist())
                    if key=="clap":
                        body=decode201(x[20:],rig)
                        clips.append(cadence(body["joints"],body["pose_mats"]))
                np.savez(folder/f"part_{n}_{i}.npz",motion=z,ids=np.array([r["case_id"] for r in batch]))
            print("PILOT",seed,stage,n,dict(stats),dict(reason),flush=True)
        summary=describe(clips)
        print("REPEAT",seed,stage,summary,flush=True)
        write(folder/"scores.json",dict(meta=engine.meta,probe=sha256(Path(__file__)),
              digest=digest(rows),cases=cases,claps=summary))
    finally:
        engine.ad.remove()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int)
    p.add_argument("stage")
    p.add_argument("--tag",default="pilot")
    a=p.parse_args()
    run(a.seed,a.stage,a.tag)
