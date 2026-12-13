"""Screen small adjustments on training-side development files only."""
import argparse
from collections import defaultdict
import numpy as np
import torch
from round1.codec import check,decode201
from round3.protocol import PACK,load_json,write
from round3.metrics import geodesic
from round7.metrics import evaluate
from round7.exposure import describe
from round7.learn import SEEDS
from .data import root
from round9.witness import template,check_mesh,summary
from round9.shape import identity as baseline
from .clearance import identity
from .pilot import scores


@torch.no_grad()
def main(opts):
    torch.set_num_threads(2)
    rig=np.load(PACK/"rest.npy",allow_pickle=False)
    display=template()[0][0]

    rows={}
    cases={}
    pairs=defaultdict(dict)
    claps=[]
    velocity=[]
    for seed in SEEDS:
        folder=root()/"dev"/f"{opts.stage}_{seed}"
        doc=load_json(folder/"scores.json")
        for path in sorted(folder.glob("part_*.npz")):
            with np.load(path,allow_pickle=False) as b:
                ids=list(b["ids"])
                flags=[doc["cases"][k]["row"]["action"] in ("clap","salute") for k in ids]
                if opts.brief and not any(flags):
                    continue
                data=b["motion"].copy()
            x=torch.tensor(data[:,20:,:],dtype=torch.float32)
            y=x
            check(y.isfinite().all() and torch.equal(x[...,:99],y[...,:99]),"invalid surface adjustment")
            for i,k in enumerate(ids):
                task=doc["cases"][k]["row"]
                key=task["action"]
                if opts.brief and not flags[i]:
                    continue
                z=data[i].copy()
                z[20:]=y[i].numpy()
                mode="novel" if key=="salute" else "primary"
                cid=f"{seed}_{k}"
                proxy=evaluate(z,task,rig,mode)
                cases[cid]=dict(row=task,proxy=proxy)
                alt=evaluate(z,task,display,mode)
                rows[cid]=dict(row=task,proxy=alt)
                if key=="clap":
                    claps.append(proxy["clap"])
                if flags[i]:
                    q=decode201(z,rig)["pose_mats"][:,16:22]
                    velocity.append(float(30*geodesic(q[1:],q[:-1]).max()))
                    pairs[key][cid]=check_mesh(dict(native=z[20:],rest=display),key,sweep=opts.sweep)
    stats={k:summary(v) for k,v in pairs.items()}
    cadence=describe(claps)
    def collect(v):
        return dict(scores(dict(cases=v,claps=cadence)))
    out=dict(source=identity() if opts.stage.startswith("safe_") else baseline(),study=collect(cases),display=collect(rows),cadence=cadence,
             speed=np.percentile(velocity,[50,90,100]).tolist(),
             contact=stats)
    print(out,flush=True)
    check(opts.name.isidentifier() and not (root()/(opts.name+".json")).exists(),"new diagnostic required")
    write(root()/(opts.name+".json"),dict(**out,details=pairs))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--stage",default="r8")
    p.add_argument("--brief",action="store_true")
    p.add_argument("--sweep",action="store_true")
    main(p.parse_args())
