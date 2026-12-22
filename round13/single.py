"""Re-run the original no-prefix arm after binding the selected research boundary."""
import argparse
import numpy as np
import torch

from round1.codec import read_npz,sha256,check
from round3.protocol import ROOT,bins,load_json,write
from round4.baselines import datasets,PROTOCOL,init
from round4.evidence import score
from round5.clean import digest
from round7.learn import SEEDS
from round8.center import Single
from round11.binding import install
from round11.paths import device
from .field import Controller
from .client import recipe
from .paths import root


@torch.no_grad()
def run(seed):
    device()
    evaluate(seed)


@torch.no_grad()
def evaluate(seed):
    """Same paired inference after the calling runner verifies its offline GPU."""
    init()
    source=ROOT/"predictions/hy"
    ctrl=load_json(source/"complete.json")
    sets,past=datasets()
    rows=sets["primary"]
    path=root()/"bypass"/str(seed)
    path.mkdir(parents=True,exist_ok=False)
    engine=Single(rows,seed,"episode")
    try:
        base,model=install(engine.ad,seed)
        engine.ad=Controller(base)
        check(ctrl["manifest"]==PROTOCOL and ctrl["batch"]==10 and
              ctrl["checkpoint"]==engine.b.checkpoint,"wrong control")
        out={}
        hashes={}
        for i,(h,n,batch) in enumerate(bins(rows,10)):
            if h:
                continue
            f=source/f"pack_{i:03}.npz"
            check(sha256(f)==ctrl["files"][f.name],"reference motion")
            prior=read_npz(f)
            raw=engine.draw(batch,past,h,n).cpu().numpy()
            check(prior["ids"].tolist()==[r["case_id"] for r in batch] and
                  raw.shape==prior["base"].shape,"unpaired bypass")
            dest=path/f.name
            with dest.open("xb") as fp:
                np.savez(fp,ids=prior["ids"],result=raw)
            hashes[f.name]=sha256(dest)
            for r,x,y in zip(batch,raw,prior["base"]):
                hit=score(x,r,past["P01"]["rest_joints"])["success"]
                out[r["case_id"]]=dict(equal=np.array_equal(x,y),success=bool(hit),
                                       delta=float(np.max(np.abs(x-y))))
        summary=dict(n=len(out),equal=sum(v["equal"] for v in out.values()),
                     semantic=sum(v["success"] for v in out.values()),
                     delta=max(v["delta"] for v in out.values()))
        check(len(out)==160,"missing bypass results")
        check(summary["equal"]==160 and summary["delta"]==0. and summary["semantic"]==110,
              "no-prefix regression")
        write(path/"summary.json",dict(model=model,seed=seed,code=recipe(),hashes=hashes,
              data=digest([r for r in rows if not r["prefix_id"]]),results=out,**summary))
        print("BYPASS",seed,summary,flush=True)
    finally:
        engine.ad.remove()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seed",type=int,choices=SEEDS)
    run(p.parse_args().seed)
