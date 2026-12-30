"""Screen small adjustments on training-side development files only."""
import argparse
from collections import defaultdict
import numpy as np
import torch
from round1.codec import check,decode201
from round3.protocol import PACK,load_json,write
from round3.metrics import geodesic
from round3.intent import EXPRESS
from round4.geometry import relative
from round7.metrics import evaluate
from round7.exposure import describe
from round7.learn import SEEDS
from .data import root,parent
from .witness import template,check_mesh,summary
from .shape import identity,Correction
from .pilot import scores


@torch.no_grad()
def main(opts):
    torch.set_num_threads(2)
    rig=np.load(PACK/"rest.npy",allow_pickle=False)
    display=template()[0][0]
    layer=Correction().eval()
    rows={}
    cases={}
    pairs=defaultdict(dict)
    claps=[]
    angle=[]
    velocity=[]
    for seed in SEEDS:
        folder=(parent()/"prior_dev"/f"episode_{seed}" if opts.stage=="r8" else
                root()/opts.folder/f"{opts.stage}_{seed}")
        doc=load_json(folder/"scores.json")
        for path in sorted(folder.glob("part_*.npz")):
            with np.load(path,allow_pickle=False) as b:
                ids=list(b["ids"])
                flags=[doc["cases"][k]["row"]["action"] in ("clap","salute") for k in ids]
                if opts.brief and not any(flags):
                    continue
                data=b["motion"].copy()
            x=torch.tensor(data[:,20:,:],dtype=torch.float32)
            n=torch.full((len(x),),x.shape[1])
            kind=torch.full_like(n,EXPRESS)
            if not opts.raw:
                y=layer.adjust(x,n,kind)
                a=y[...,:135]
                y=torch.cat((a,relative(a,torch.as_tensor(rig,dtype=x.dtype))),-1)
            else:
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
                    original=decode201(data[i],rig)["pose_mats"][:,16:22]
                    q=decode201(z,rig)["pose_mats"][:,16:22]
                    angle.append(float(geodesic(q,original).max()))
                    velocity.append(float(30*geodesic(q[1:],q[:-1]).max()))
                    pairs[key][cid]=check_mesh(dict(native=z[20:],rest=display),key,sweep=opts.sweep)
    stats={k:summary(v) for k,v in pairs.items()}
    cadence=describe(claps)
    def collect(v):
        return dict(scores(dict(cases=v,claps=cadence)))
    out=dict(source=identity(),study=collect(cases),display=collect(rows),cadence=cadence,
             rotation=np.percentile(angle,[50,90,100]).tolist(),speed=np.percentile(velocity,[50,90,100]).tolist(),
             contact=stats)
    print(out,flush=True)
    check(opts.name.isidentifier() and not (root()/(opts.name+".json")).exists(),"new diagnostic required")
    write(root()/(opts.name+".json"),dict(**out,details=pairs))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--stage",default="r8")
    p.add_argument("--folder",default="pilot")
    p.add_argument("--raw",action="store_true")
    p.add_argument("--brief",action="store_true")
    p.add_argument("--sweep",action="store_true")
    main(p.parse_args())
