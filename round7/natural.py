"""A local temporal velocity residual for a single Lite latent. No motion keys or clock."""
import torch
from torch import nn
from torch.nn import functional as F


def embedding(sentence, lexical):
    a = F.normalize(sentence.float().reshape(-1,768),dim=-1)
    return torch.cat([a*.78**.5, lexical*.22**.5], -1)


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.mix = nn.Conv1d(width, width, 5, dilation=dilation, padding=dilation*2)
        self.out = nn.Linear(width, width)
        self.affine = nn.Linear(width, 2*width)

    def forward(self, x, cond, valid):
        a,b = self.affine(cond).chunk(2,-1)
        u = F.silu(self.norm(x)*(1+a[:,None])+b[:,None])*valid
        v = self.mix(u.transpose(1,2)).transpose(1,2)
        return x+self.out(F.silu(v))


class NaturalFlow(nn.Module):
    """Rectified flow on observed local rotations with the SAME x and t as Lite.

    Keys are text embeddings for the full training curriculum, including open
    vocabulary replay. Values encode which joints have local supervision. The
    native prior retains authority outside supported regions of language space.
    """
    def __init__(self, count, width=128):
        super().__init__()
        self.register_buffer("keys",torch.zeros(count,1536))
        self.register_buffer("parts",torch.zeros(count,10))
        self.language = nn.Linear(1536, width)
        self.cond = nn.Sequential(nn.Linear(width+12,width),nn.SiLU(),nn.Linear(width,width))
        self.inputs = nn.Linear(60,width)
        self.blocks = nn.ModuleList([Block(width,d) for d in (1,2,4,8,4,2,1)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,60))

    def encode(self, sentence, lexical):
        z = embedding(sentence,lexical)
        sim = z @ self.keys.T
        w = (sim*45.).softmax(-1)
        parts = w @ self.parts
        # Confidence is continuous over the entire training corpus. Uncertain
        # words must not erase the motion of the native text-conditioned flow.
        trust = torch.sigmoid(28.*(sim.amax(-1,keepdim=True)-.655))
        ctx = self.language(10.*(.12*z + .88*(w @ self.keys)))
        return ctx, parts, trust

    def forward(self, x, t, ctx, parts, valid):
        time = t[:,None,None]
        var = time.square()+(1.-time).square()
        sd = var.sqrt()
        u = x/sd*parts[:,None].repeat_interleave(6,-1)
        c = self.cond(torch.cat([ctx, parts, t[:,None]*3., (1.-t[:,None])*3.], -1))
        v = self.inputs(u)
        for layer in self.blocks:
            v = layer(v,c,valid[...,None])
        return (2.*time-1.)/var*x + self.out(v)/sd
