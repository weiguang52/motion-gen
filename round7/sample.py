"""One conditional CFG pair per step. No-prefix samples go through stock Lite."""
import argparse
from collections import Counter
from pathlib import Path
import os
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import pad

from round1.backends import Backend
from round1.codec import check, sha256, decode201
from round3.protocol import DATA, HYPER, PACK, write, bins
from round3.sample import Runner, dup, rng
from round3.train import nulls
from round4.baselines import datasets, init, PROTOCOL, record
from round4.evidence import score
from round5.sample import count_steps, verified
from round5.text import plan_text
from .field import parse, Field
from .data import root


def recipe():
    return {k:sha256(Path(__file__).with_name(k+".py")) for k in
            ("sample","field","natural","sole","calibrate")}


class Single(Runner):
    def __init__(self, rows, seed):
        path, manifest = verified("r5_4k")
        self.arm, self.opt = "hy",HYPER["hy"]
        self.prompts = list(dict.fromkeys(r["prompt"] for r in rows))
        for row in rows:
            p = plan_text(row["prompt"],True)[1]
            if p not in self.prompts:
                self.prompts.append(p)
        cfg = SimpleNamespace(arm="hy",dataset=DATA,weights=Path(os.environ["HYC"]))
        self.b = Backend(cfg,[{"text":p} for p in self.prompts])
        self.ad = Field(self.b.model,path,seed).cuda().eval()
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

    def draw(self, rows, past, h, n, strength=1.):
        b = len(rows)
        with count_steps(self.b.model,b):
            if not h:
                return super().draw(rows,past,h,n,False,skip=False)
            check(h==20 and 20<=n<=180,"unsupported research length")
            history = [past[r["prefix_id"]] for r in rows]
            ori = torch.as_tensor(np.stack([a["hy"] for a in history]),device="cuda",dtype=torch.float32)
            clean = torch.where(self.keep,(ori-self.mu)/self.scale,0.)
            noise = torch.stack([torch.randn(n,self.d,generator=rng(r["seed"]),device="cuda") for r in rows])
            x = pad(noise,(0,0,0,340-n))
            valid = torch.arange(360,device="cuda")[None].expand(b,-1)<h+n
            plans = [parse(r["prompt"],a["joints"]) for r,a in zip(rows,history)]
            emb = self.embeddings([{"prompt":p.text} for p in plans])
            aux, ctx = self.ad.conditions(clean,valid,plans,emb[0][b:],strength)
            self.coverage = aux[8].unflatten(-1,(10,6))[...,0]
            valid2 = dup(valid)
            with self.ad.enabled(*ctx):
                for i in range(16):
                    t = self.grid[i]
                    z = dup(torch.cat((clean,x),1))
                    u,v = self.b.predict(z,t.expand(2*b),valid2,emb)[:,h:].float().chunk(2)
                    raw = u+5.*(v-u)
                    p = self.ad.velocity(raw,x,t.expand(b),aux,self.mu,self.scale,self.keep,self.rest)
                    if i==15:
                        p = self.ad.terminal(x,p,aux,self.mu,self.scale,self.keep)
                    x = x+p/16.
            y = x[:,:n]*self.std+self.mu
            check(torch.isfinite(y).all(),"nonfinite proposal")
            return torch.cat((ori,y),1)


@torch.no_grad()
def main(seed, trial, diagnostic):
    from .protocol import cadence
    from .exposure import describe
    check(trial.isidentifier(), "invalid run folder")
    out = root()/str(seed)/trial
    init()
    sets,past = datasets()
    engine = Single(sets["primary"],seed)
    try:
        if diagnostic:
            out.mkdir(exist_ok=False)
            stats, scope, claps = Counter(), {}, []
            rows = [r for r in sets["primary"] if r["condition"]=="express"]
            for i,(h,n,rr) in enumerate(bins(rows,10)):
                y = engine.draw(rr,past,h,n).cpu().numpy()
                np.savez(out/f"part{i}.npz",result=y,ids=[r["case_id"] for r in rr])
                for r,x,a in zip(rr,y,engine.coverage.cpu().numpy()):
                    rest = past[r["prefix_id"]]["rest_joints"]
                    action = r["action"]
                    m = score(x,r,rest)
                    stats[action] += int(m["continuous_success"])
                    stats["seam"] += int(m["seam_ok"])
                    stats["fast"] += int(m["angular_peak"]>740)
                    stats["pass"] += int(m["continuous_success"])
                    scope[action] = np.round(a[[0,4,5]].astype(float),3).tolist()
                    if action=="clap":
                        q = decode201(x[h:],rest)
                        claps.append(cadence(q["joints"],q["pose_mats"]))
                if i%5==4:
                    print("probe",i,stats,scope,flush=True)
            print("PILOT",stats,scope,describe(claps))
            write(out/"pilot.json",dict(meta=engine.meta,stats=dict(stats),scope=scope,clap=claps))
        else:
            for tag in ("primary","swap"):
                record(out,tag,sets[tag],past,{"result":engine.draw},engine.meta)
    finally:
        engine.ad.remove()


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--trial",default="raw")
    p.add_argument("--diagnostic",action="store_true")
    args = p.parse_args()
    main(args.seed,args.trial,args.diagnostic)
