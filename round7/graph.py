"""Capture the same single-stream update as the offline sampler, final layer included."""
from pathlib import Path

import numpy as np
import torch
from round1.codec import check, decode201, sha256
from round3.protocol import PACK
from round3.sample import dup, rng
from round5.graph import Compiled
from round5.rig import validate
from round5.sample import verified
from .field import parse, Field


class NaturalGraph(Compiled):
    separate_terminal = True

    def __init__(self, runtime, variant, case):
        check(not runtime.compiled and runtime.gpu_post and runtime.dtype == "fp32"
              and runtime.experiments.trim == "off" and runtime.experiments.precision == "strict"
              and torch.cuda.device_count() == 1, "noncanonical HY runtime")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.rt = runtime
        self.pipe = runtime.pipeline
        self.rig, self.display = validate(PACK, runtime)
        self.model = self.pipe.motion_transformer
        # Remove only the stock experiment counter wrapper in this disposable worker.
        # The numerical network below is the actual upstream forward method.
        self.model.forward = type(self.model).forward.__get__(self.model)
        self.mu = self.pipe.mean.flatten().float()
        std = self.pipe.std.flatten().float()
        self.enabled = std >= .001
        self.std = torch.where(self.enabled, std, 1.)
        self.out_std = torch.where(self.enabled, std, 0.)
        self.rest = torch.tensor(self.rig, device="cuda", dtype=torch.float32)
        path, info = verified("r5_4k")
        self.ad = Field(self.model,path,int(variant.removeprefix("r7_"))).cuda().eval()
        check([sha256(Path("stats")/name) for name in ("Mean.npy", "Std.npy")] == info["stats"],
              "wrong normalization")
        self.grid = torch.linspace(0, 1, 17, device="cuda")
        self.level = torch.zeros(1, device="cuda")
        self.variant, self.delta = variant, self.ad.record["sha256"]
        self.merged = False
        self.guard = []
        self.bake(case)

    def inputs(self, features, prefix, info, n, seed):
        check(20<=n<=180, 'unsupported length')
        g = features["text_vec_raw"].float()
        c = features["text_ctxt_raw"].float()
        length = features["text_ctxt_raw_length"].to(g.device)
        check(g.shape == (1, 1, 768) and c.shape[0] == 1 and c.shape[1] <= 128, "text shape")
        c = torch.nn.functional.pad(c, (0, 0, 0, 128-c.shape[1]))
        valid_text = torch.arange(128, device="cuda")[None] < length[:, None]
        c = torch.where(valid_text[..., None], c, 0.)
        g2 = torch.cat((self.pipe.null_vtxt_feat.expand_as(g), g))
        c2 = torch.cat((self.pipe.null_ctxt_input.expand_as(c), c))
        clean = torch.as_tensor(prefix, device="cuda", dtype=torch.float32)[None]
        clean = torch.where(self.enabled, (clean-self.mu)/self.std, 0.)
        valid = torch.arange(360, device="cuda")[None] < n+20
        x = torch.randn(n, 201, device="cuda", generator=rng(seed))
        x = torch.nn.functional.pad(x, (0, 0, 0, 340-n))[None]
        aux, ctx = self.ad.conditions(clean,valid,[info],g)
        return (x,clean,g2,c2,dup(valid_text),dup(valid),*aux),ctx

    def prepare_text(self, prefix, text):
        check(prefix.shape==(20,201) and np.isfinite(prefix).all(),"history")
        return parse(text,decode201(prefix,self.rig)["joints"])

    def advance(self, model, args, t, last):
        x,clean,g,c,text_mask,valid = args[:6]
        z = dup(torch.cat((clean,x),1))
        v = model(x=z,timesteps=t.expand(2),vtxt_input=g,ctxt_input=c,
                  x_mask_temporal=valid,ctxt_mask_temporal=text_mask)
        u,p = v[:,20:].float().chunk(2)
        raw = u+5.*(p-u)
        aux = args[6:]
        update = self.ad.velocity(raw,x,t,aux,self.mu,self.std,self.enabled,self.rest)
        if last:
            update = self.ad.terminal(x,update,aux,self.mu,self.std,self.enabled)
        x.add_(update/16.)

    def step(self,model,args,t):
        self.advance(model,args,t,False)

    def terminal_step(self,model,args,t):
        self.advance(model,args,t,True)
