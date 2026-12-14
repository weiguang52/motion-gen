"""Counterfactuals for an isolated R11 graph. Never imported by the candidate."""
import torch
from round1.codec import check
from round4.geometry import relative
from round4.control import velocity_target
from round5.worker import main
from round8 import field as original
from round8.center_graph import CenterGraph
from round11.binding import install
from round11.worker import Graph, Worker


class Counterfactual:
    def __init__(self, base):
        self.base = base
        self.mode = 0

    def __getattr__(self, key):
        return getattr(self.base, key)

    def conditions(self, *args, **kw):
        aux, ctx = self.base.conditions(*args, **kw)
        return (*aux, torch.full((1,), self.mode, dtype=torch.long, device=aux[0].device)), ctx

    def velocity(self, raw, x, t, aux, mu, std, keep, rest):
        # Modes 2/3 intervene only in the recurrent velocity, after common noise centering.
        values = list(aux[:-1])
        mode = aux[-1]
        unpin = (mode == 2) & values[9]
        values[9] = values[9] & ~unpin
        values[8] = torch.where((mode == 3)[:, None], 0., values[8])
        v = self.base.velocity(raw, x, t, tuple(values), mu, std, keep, rest)
        # Unpin only the persistent stance. Restore the same XYZ consistency term.
        y = torch.where(keep, x+(1.-t[:, None, None])*v, 0.)*std+mu
        z = torch.where(keep[135:], (relative(y, rest)-mu[135:])/std[135:], 0.)
        other = v[..., 135:]
        delta = .9*(velocity_target(z, x[..., 135:], t)-other)
        return torch.cat((v[..., :135], torch.where(unpin[:, None, None], other+delta, other)), -1)

    def terminal(self, x, v, aux, mu, std, keep):
        # The graph records this one gate between support and sole. No library
        # function or saved checkpoint is changed after tracing the graph.
        implementation = original.support
        def selected(seq, prev, n, heading, standing, rest):
            return implementation(seq, prev, n, heading, standing & (aux[-1] != 1), rest)
        try:
            original.support = selected
            return self.base.terminal(x, v, aux[:-1], mu, std, keep)
        finally:
            original.support = implementation


class Probe(Graph):
    def bake(self, case):
        self.variant = self.target
        installed, self.delta = install(self.ad, int(self.target.split("_")[1]))
        self.ad = Counterfactual(installed)
        try:
            CenterGraph.bake(self, case)
        finally:
            for rope, original_table, _ in self.tables or ():
                rope.freqs_cis = original_table


class ProbeWorker(Worker):
    compiler = Probe

    def generate(self, req, *, audit=False):
        check(not audit, "offline probe only")
        self.engine.ad.mode = self.count % 4
        result = super().generate(req)
        check(self.engine.buffers[-1].item() == (self.count-1) % 4, "stale intervention")
        return result


if __name__ == "__main__":
    main(ProbeWorker)
