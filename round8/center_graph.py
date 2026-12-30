"""One static local-flow graph for prefix replay; unchanged f993bfa DiT and terminal."""
import os

import torch
from round1.codec import check
from round3.sample import dup
from .center import attenuate
from .graph import Graph
from .worker import Research


class CenterGraph(Graph):
    def inputs(self, features, prefix, info, n, seed):
        args, ctx = super().inputs(features, prefix, info, n, seed)
        return (attenuate(args[0], n, args[6+8]), *args[1:]), ctx

    def bake(self, case):
        # Trace velocity alone at the fixed shapes used by the captured graph.
        # Model, masks, start, language & duration stay live graph inputs.
        self.compiled_velocity = None
        if os.environ.get("R8_FUSE") == "1":
            from torch.fx.experimental.proxy_tensor import make_fx
            prefix, info, features, n, seed = case
            args, _ = self.inputs(features, prefix, info, n, seed)
            x = args[0]
            raw = torch.zeros_like(x)
            t = x.new_full((1,), .5)
            aux = args[6:]

            def velocity(raw, x, t, aux):
                return self.ad.velocity(raw,x,t,aux,self.mu,self.std,self.enabled,self.rest)

            traced = make_fx(velocity)(raw,x,t,aux)
            self.compiled_velocity = torch.compile(traced,dynamic=False,fullgraph=True,
                                                    options={"triton.cudagraphs":False})
            actual = self.compiled_velocity(raw,x,t,aux)
            torch.testing.assert_close(actual, velocity(raw,x,t,aux),atol=2.e-4,rtol=2.e-4)
        super().bake(case)
        check(all(p.get("merged_vs_compiled", p.get("unmerged_vs_compiled"))["max_mm"] < 1.
                  for p in self.guard), "compiled motion parity")

    def advance(self, model, args, t, last):
        x,clean,g,c,text_mask,valid = args[:6]
        z = dup(torch.cat((clean,x),1))
        v = model(x=z,timesteps=t.expand(2),vtxt_input=g,ctxt_input=c,
                  x_mask_temporal=valid,ctxt_mask_temporal=text_mask)
        u,p = v[:,20:].float().chunk(2)
        raw = u+5.*(p-u)
        aux = args[6:]
        if self.compiled_velocity is not None and model is not self.model:
            update = self.compiled_velocity(raw,x,t,aux)
        else:
            update = self.ad.velocity(raw,x,t,aux,self.mu,self.std,self.enabled,self.rest)
        if last:
            update = self.ad.terminal(x,update,aux,self.mu,self.std,self.enabled)
        x.add_(update/16.)


class CenterWorker(Research):
    compiler = CenterGraph
