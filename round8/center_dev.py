"""Same training-side histories, sentences, lengths, batches and RNG as round8.pilot."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from round1.codec import check, sha256
from round3.protocol import write, load_json
from round4.baselines import init
from round5.clean import digest
from round7.exposure import describe
from round7.learn import SEEDS
from round7.metrics import evaluate
from .center import Single, identity
from .data import root
from .decide import summarize
from .pilot import roster


@torch.no_grad()
def pilot(seed):
    init()
    rows,past=roster()
    folder=root()/"prior_dev"/f"episode_{seed}"
    folder.mkdir(exist_ok=False,parents=True)
    engine=Single(rows,seed,"episode")
    try:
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
                name=f"part_{n}_{i}.npz"
                if n==180:
                    with np.load(root()/"choose"/folder.name/name,allow_pickle=False) as original:
                        check(np.array_equal(original["motion"],data),"long output changed")
                np.savez(folder/name,motion=data,ids=np.array([r["case_id"] for r in batch]))
        write(folder/"scores.json",dict(meta=engine.meta,probe=sha256(Path(__file__)),
              digest=digest(rows),cases=cases,claps=describe(clips)))
    finally:
        engine.ad.remove()


def decide():
    out={}
    for tag in ("choose","prior_dev"):
        total=Counter()
        rows=[]
        for seed in SEEDS:
            p=root()/tag/f"episode_{seed}"/"scores.json"
            evidence=load_json(p)
            expected=identity() if tag=="prior_dev" else None
            check(evidence["meta"].get("innovation")==expected,"wrong pilot")
            row=summarize("episode",seed,tag)
            total.update(row["cases"])
            rows.append(row)
        out[tag]=dict(counts=dict(total),summaries=rows)
        print(tag,dict(total),flush=True)
    a,b=[out[k]["counts"] for k in ("choose","prior_dev")]
    ok=b["passed"]>a["passed"] and b["side"]>a["side"] and b["seams"]>=a["seams"]
    write(root()/"paired_dev.json",dict(rows=out,pass_gate=ok,code=identity()))
    check(ok,"keep original sampler")
    print("PRIOR_DEV_GATE",ok)


if __name__=="__main__":
    decide()
