"""No-history trajectories from the unmodified Lite model on train captions only."""
from pathlib import Path

import numpy as np
import torch

from round1.codec import check, sha256
from round3.compose import VERBS
from round3.protocol import write, HYPER
from round3.sample import Runner
from round4.baselines import init
from round5.clean import digest
from .data import links, root, PARENT


def curriculum():
    source, _, _ = links()
    phrases = []
    replay = sorted({r["text"] for r in source["records"] if r["pool"]=="gesture_replay"
                     or (r["pool"]=="local" and not r["action"])})
    for n in (90, 180):
        for k, forms in sorted(VERBS.items()):
            for i in range(12):
                phrases.append(dict(prompt="A person "+forms[i%len(forms)]+".",
                                  frames=n, family="paired", category=k))
        for text in replay[int(n==180)::2]:
            phrases.append(dict(prompt=text, frames=n, family="diverse", category=None))
    return [dict(p, seed=724000+i) for i,p in enumerate(phrases)]


@torch.no_grad()
def generate():
    init()
    rows = curriculum()
    out = root()/"teacher"
    out.mkdir(exist_ok=False)
    b = Runner("hy", rows)
    b.ad.remove()
    check(not b.ad.handles and not any(p.requires_grad for p in b.b.model.parameters()),
          "expected frozen vanilla network")
    lang = np.stack([g.reshape(-1).float().numpy() for g,c in b.b.text])
    check(lang.shape == (len(b.prompts),768), "sentence vector dimensions")
    np.save(out/"language.npy",lang,allow_pickle=False)
    writes = {}
    for n in (90,180):
        local = [r for r in rows if r["frames"]==n]
        for i in range(0,len(local),10):
            batch = local[i:i+10]
            x = b.draw(batch,{},0,n,False).cpu().numpy()
            check(x.shape == (len(batch),n,201) and np.isfinite(x).all(),"invalid teacher")
            f = out/f"native_{n}_{i}.npy"
            np.save(f,x[...,75:135],allow_pickle=False)
            writes[f.name]=sha256(f)
            if i%50==0:
                print("NATIVE",n,i,len(local),flush=True)
    write(out/"manifest.json",dict(source=sha256(Path(__file__)),base=b.b.checkpoint,parent=PARENT,
          config=b.b.config_sha,stats=b.manifest["mean_std_sha256"],recipe=HYPER["hy"],captions=b.prompts,
          files=writes,rows=rows,digest=digest(rows),language=sha256(out/"language.npy")))
    print("TEACHER",len(rows),len(b.prompts),sha256(out/"manifest.json"))


if __name__=="__main__":
    generate()
