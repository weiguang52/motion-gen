"""Calibration from training exposure alone. Never look up a motion or an action."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from round1.codec import check, sha256
from round3.protocol import load_json, write
from .bank import records
from .data import root
from .natural import embedding


def collect():
    rows, prompts, _, _ = records()
    index = {k:i for i,k in enumerate(prompts)}
    count = np.zeros(len(prompts), np.float32)
    parts = np.zeros((len(prompts),10),np.float32)
    replay = np.zeros_like(count)
    for sid, x, mask, phrases, origin, _ in rows:
        for p in phrases:
            i = index[p]
            if origin=="real":
                count[i] += 1./len(phrases)
                parts[i] += mask/len(phrases)
            else:
                replay[i] += 1./len(phrases)
    check(abs(count.sum()-501)<.01 and replay.sum()==568 and np.all(count+replay>0),
          "language calibration coverage")
    # Bayesian smoothing across text, not an action-specific gain. Repeated
    # synthetic translations are not independent human evidence.
    parts = parts/np.maximum(count[:,None],1.)
    return dict(count=count,parts=parts,replay=replay)


def build():
    data = collect()
    f = root()/"calibration.npz"
    with f.open("xb") as file:
        np.savez(file,**data)
    write(root()/"calibration.json",dict(sha256=sha256(f),
          parent=sha256(root()/"teacher/manifest.json"), corpus=sha256(root()/"supplement/manifest.json"),
          source=sha256(Path(__file__)),n=len(data["count"]),observed=float(data["count"].sum())))
    print("CALIBRATED",len(data["count"]),data["count"].sum(),sha256(f))


class Evidence(nn.Module):
    def __init__(self, meta):
        super().__init__()
        info = load_json(root()/"calibration.json")
        path = root()/"calibration.npz"
        check(info["parent"]==meta["corpus"]["teacher"] and info["corpus"]==meta["corpus"]["source"]
              and info["source"]==sha256(Path(__file__)) and sha256(path)==info["sha256"],
              "stale observation weights")
        self.identity = info["sha256"]
        with np.load(path,allow_pickle=False) as a:
            self.register_buffer("observed",torch.tensor(a["count"]))
            self.register_buffer("available",torch.tensor(a["parts"]))

    def forward(self, flow, sentence, lexical):
        z = embedding(sentence,lexical)
        sim = z @ flow.keys.T
        weights = (sim*55.+(self.observed+.35).log()).softmax(-1)
        # Diffuse matches and one-off teacher samples leave more to the
        # native denoiser. Still condition the denoiser on the exact full text.
        trust = ((sim*weights).sum(-1,keepdim=True)-.65).mul(32.).sigmoid()
        joint = (weights @ self.available + .02*(weights @ flow.parts))/1.02
        ctx = flow.language(10.*(.12*z+.88*(weights @ flow.keys)))
        return ctx,joint,trust


if __name__=="__main__":
    build()
