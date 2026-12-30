"""Ablate the timing of the history prior without changing what is sampled."""
import torch

from .release import Boundary
from round1.codec import check

TRIALS = ("b18", "a08", "a16", "b12", "v18", "v20")


class Early(Boundary):
    """An alternative prior only while the state is noisy, never on the final estimate."""
    def __init__(self, field, steps):
        super().__init__(field, 18, False)
        self.steps = steps

    def conditions(self, clean, valid, plans, sentence, strength=1.):
        aux, ctx = self.field.conditions(clean, valid, plans, sentence, strength)
        active = aux[4][:, :1] | aux[9][:, None]
        return (*aux, clean[:, -2:, 75:135], active[..., None] & self.mask), ctx

    def velocity(self, raw, x, t, aux, mu, std, keep, rest):
        blend = aux[1]
        w = (1.-t[:, None, None]*16./(self.steps-1)).clamp(0., 1.)
        active = torch.where(aux[-1], w, 1.)*blend[..., 75:135]
        faded = torch.cat([blend[..., :75], active, blend[..., 135:]], -1)
        cache = (aux[0], faded, *aux[2:-2])
        return self.field.velocity(raw, x, t, cache, mu, std, keep, rest)


def build(field, stage):
    check(stage in TRIALS, "unexpected development trial")
    if stage.startswith("a"):
        return Early(field, int(stage[1:]))
    return Boundary(field, int(stage[1:]), stage.startswith("v"))
