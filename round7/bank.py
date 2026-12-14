"""Load ordered, unretimed 30 Hz tracks from local-only supervision and teacher replay."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from round1.backends import WEIGHTS
from round1.codec import check, sha256, read_npz, rot6d_to_matrix, rotation_matrix
from round3.compose import PARTS, VERBS
from round3.protocol import PACK, load_json
from round5.clean import digest
from round5.text import word_features
from .data import root, links, PARENT, AUDIT
from .teacher import curriculum
from .natural import embedding


def parts(names):
    return np.array([float(any(i in PARTS[k] for k in names)) for i in range(12,22)], np.float32)


def records():
    past, held, old = links()
    base = root()/"supplement"
    add = load_json(base/"manifest.json")
    check(add["source"] == AUDIT and add["digest"] == digest(add["rows"]) and
          add["code"] == sha256(Path(__file__).with_name("data.py")), "supplement identity")
    sample = []
    observed = {}
    for r in [x for x in past["records"] if x["pool"]=="local"] + add["rows"]:
        sid = r["id"]
        if r.get("dataset"):
            check(r["scope"]=="noncommercial_research/local_only" and r["split"]=="train" and
                  not held.intersection([r["actor"],r["group"]]) and r["group"] not in old,
                  "unapproved supplement")
            f = base/(sid+".npy")
            check(sha256(f)==r["sha256"], "supplement hash")
            local = np.load(f,allow_pickle=False)
        else:
            f = PACK/"features"/(sid+".npz")
            check(sha256(f)==r["sha256"], "prior hash")
            local = read_npz(f)["hy"][:,75:135]
        mask = parts(r["parts"])
        a = local.reshape(len(local),10,6)
        check(a.shape[0] == r["frames"] and not a[:,mask==0].any() and
              rotation_matrix(rot6d_to_matrix(a[:,mask==1])), "invalid local-only data")
        key = r["action"]
        if key:
            check(np.array_equal(observed.setdefault(key,mask),mask), "inconsistent region")
            phrases = ["A person "+v+"." for v in VERBS[key]]
        else:
            phrases = [r["text"]]*2
        sample.append((sid,local,mask,phrases,"real",key))
    folder = root()/"teacher"
    meta = load_json(folder/"manifest.json")
    check(meta["parent"]==PARENT and meta["base"]==WEIGHTS["hy"] and
          meta["rows"]==curriculum() and meta["digest"]==digest(meta["rows"])
          and meta["source"]==sha256(Path(__file__).with_name("teacher.py")) and
          meta["language"]==sha256(folder/"language.npy"), "distillation source")
    lang = np.load(folder/"language.npy",allow_pickle=False)
    for n in (90,180):
        group = [r for r in meta["rows"] if r["frames"]==n]
        for i in range(0,len(group),10):
            f = folder/f"native_{n}_{i}.npy"
            check(sha256(f)==meta["files"][f.name],"teacher hash")
            seq = np.load(f,allow_pickle=False)
            check(seq.shape==(len(group[i:i+10]),n,60) and np.isfinite(seq).all(),"teacher length")
            for r, local in zip(group[i:i+10],seq):
                key = r["category"]
                mask = observed.get(key,np.ones(10,np.float32))
                sample.append(("hy_"+str(r["seed"]),local,mask,[r["prompt"]]*2,r["family"],key))
    return sample, meta["captions"], lang, meta


class Corpus:
    def __init__(self, model):
        rows, captions, lang, meta = records()
        self.rows = [v[0] for v in rows]
        self.summary = dict(counts=dict(Counter(r[-2] for r in rows)),
                            ids=digest(self.rows), teacher=sha256(root()/"teacher/manifest.json"),
                            source=sha256(root()/"supplement/manifest.json"), parent=PARENT,
                            normalization=meta["stats"])
        index = {k:i for i,k in enumerate(captions)}
        lookup = torch.tensor([[index[t] for t in r[3]] for r in rows],device="cuda")
        masks = torch.tensor(np.stack([r[2] for r in rows]),device="cuda")
        text = torch.tensor(lang,dtype=torch.float32,device="cuda")
        words = torch.tensor(np.stack([word_features(s) for s in captions]), device="cuda")
        model.keys.copy_(embedding(text,words))
        freq = torch.bincount(lookup.flatten(),minlength=len(index))
        check(freq.min()>0,"missing caption")
        model.parts.index_add_(0,lookup.flatten(),masks.repeat_interleave(2,0))
        model.parts.div_(freq[:,None])
        lengths = torch.tensor([len(r[1]) for r in rows],device="cuda")
        x = np.zeros((len(rows),300,60),np.float32)
        for i,r in enumerate(rows):
            x[i,:len(r[1])] = r[1]
        check(int(lengths.max())<=300,"no temporal truncation")
        stats = [Path("stats")/p for p in ("Mean.npy","Std.npy")]
        check([sha256(p) for p in stats]==meta["stats"],"normalization drift")
        self.mu,self.std = [torch.tensor(np.load(p,allow_pickle=False).reshape(-1)[75:135],
                              dtype=torch.float32,device="cuda") for p in stats]
        self.live = self.std>=.001
        self.data = (torch.tensor(x,device="cuda")-self.mu)/self.std.clamp_min(.001)
        self.length = lengths
        self.lexical,self.text,self.mask,self.lookup = words,text,masks,lookup
        self.bins = {}
        for i,r in enumerate(rows):
            self.bins.setdefault((r[-2],r[-1]),[]).append(i)

    def batch(self, rng, generator):
        # Uniform class exposure, then uniform independent donors. The previous
        # 246, new 226 and other 29 local samples all remain eligible.
        take = []
        for key in sorted(VERBS):
            take.extend(rng.choice(self.bins["real",key],3,replace=False))
            take.append(rng.choice(self.bins["paired",key]))
        take.extend(rng.choice(self.bins["real",None],2,replace=False))
        take.extend(rng.choice(self.bins["diverse",None],6,replace=False))
        idx = torch.as_tensor(np.array(take),device="cuda")
        m = self.mask[idx]
        p = self.lookup[idx, torch.randint(0,2,idx.shape,generator=generator,device="cuda")]
        time = torch.arange(180,device="cuda")[None]
        valid = time < self.length[idx,None]
        use = m[:,None].repeat_interleave(6,-1).bool() & self.live & valid[...,None]
        start = (torch.rand(len(idx),device="cuda",generator=generator) *
                 (self.length[idx]-179).clamp_min(1)).floor().long()
        clean = torch.where(use,self.data[idx[:,None],start[:,None]+time],0.)
        noisy = torch.randn(clean.shape,device="cuda",generator=generator)
        levels = torch.rand(len(idx),device="cuda",generator=generator)
        levels = torch.where(levels<.06,0.,levels)
        y = torch.lerp(noisy,clean,levels[:,None,None])
        return (y,noisy,clean,levels,self.text[p],self.lexical[p],m,valid,use), list(map(int,take))
