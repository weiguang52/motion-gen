"""One conditional CFG pair per step. No-prefix samples go through stock Lite."""
import argparse

from pathlib import Path
import os
from types import SimpleNamespace

import numpy as np
import torch
from round1.backends import Backend
from round1.codec import check, sha256
from round3.protocol import DATA, HYPER, PACK

from round3.train import nulls
from round4.baselines import datasets, init, PROTOCOL, record

from round5.sample import verified
from round5.text import plan_text
from round7.sample import Single as Previous
from .field import Field
from .data import root


def recipe():
    return {k:sha256(Path(__file__).with_name(k+".py")) for k in
            ("sample","lexical","boundary","field","fingers","balance","sustain","episode","motion","learn","quality","data","bank")}


class Single(Previous):
    def __init__(self, rows, seed, stage=None):
        path, manifest = verified("r5_4k")
        self.arm, self.opt = "hy",HYPER["hy"]
        self.prompts = list(dict.fromkeys(r["prompt"] for r in rows))
        for row in rows:
            p = plan_text(row["prompt"],True)[1]
            if p not in self.prompts:
                self.prompts.append(p)
        cfg = SimpleNamespace(arm="hy",dataset=DATA,weights=Path(os.environ["HYC"]))
        self.b = Backend(cfg,[{"text":p} for p in self.prompts])
        self.ad = Field(self.b.model,path,seed,stage).cuda().eval()
        files = [self.b.stats/f for f in ("Mean.npy","Std.npy")]
        check(self.b.checkpoint==manifest["checkpoint"] and self.b.config_sha==manifest["config"]
              and [sha256(p) for p in files]==manifest["stats"],"wrong base")
        self.mu, self.std = [torch.as_tensor(np.load(f,allow_pickle=False).reshape(-1),
                              device="cuda",dtype=torch.float32) for f in files]
        self.keep = self.std>=.001
        self.scale = torch.where(self.keep,self.std,1.)
        self.std = torch.where(self.keep,self.std,0.)
        self.d = len(self.mu)
        self.null = nulls(self.b)
        self.grid = torch.linspace(0,1,17,device="cuda")
        self.rest = torch.tensor(np.load(PACK/"rest.npy",allow_pickle=False),
                                 device="cuda", dtype=torch.float32)
        self.meta = dict(manifest=PROTOCOL,batch=10,adapter=self.ad.record["sha256"],
               support=sha256(path),evidence=self.ad.evidence.identity,head=self.ad.contact["sha256"],checkpoint=self.b.checkpoint,
               precision="fp32",seed=seed,model_calls=16,mode=self.opt,source=recipe())


@torch.no_grad()
def main(seed,trial):
    check(trial.isidentifier(),"invalid raw folder")
    out=root()/str(seed)/trial
    check(not out.exists(),"new raw output required")
    init()
    sets,past=datasets()
    engine=Single(sets["primary"],seed)
    try:
        for tag in ("primary","swap"):
            record(out,tag,sets[tag],past,{"result":engine.draw},engine.meta)
    finally:
        engine.ad.remove()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--trial",default="raw")
    a=p.parse_args()
    main(a.seed,a.trial)
