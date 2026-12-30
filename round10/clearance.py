"""Finish R9 near-contact projection for oblique fingertips. No request text or action input."""
from pathlib import Path
import torch
from round1.codec import sha256
from round6.contact import ease
from round6.plane import expmap
from round9.shape import Correction as Prior, identity as previous, cross, dot, norm, unit, smooth


def identity():
    return {"r9": previous(), "clearance": sha256(Path(__file__))}


class Correction(Prior):
    def gap(self, w, h, axis):
        support, _ = self.support(h, axis*self.sign)
        return dot(w[..., :1, :]-w[..., 1:, :], axis)+support.sum(-2, keepdim=True)

    def clearance(self, q, blend):
        w, h = self.arms(q)
        normals = h[..., 1]*self.sign
        axis = unit(normals.mean(-2, keepdim=True))
        offset = w[..., :1, :]-w[..., 1:, :]
        axial = dot(offset, axis)
        radial = norm(offset-axis*axial)
        facing = dot(normals[..., :1, :], normals[..., 1:, :])
        # Two skew palms can already have intersecting fingers before the
        # R9 full-alignment region. First unwind the oblique approach.
        near = ease((.34-norm(offset))/.10)*ease((.23-radial)/.075)
        near = near*ease((facing+.57)/.63)*ease((axis[..., :1]+.24)/.70)
        near = near*ease((axial+.09)/.09)*blend
        deficit = (.0035-self.gap(w, h, axis)).clamp(0., .17)
        tilt = cross(normals, axis.expand_as(normals))
        change = tilt*near*ease(deficit/.08)*.81
        hand = expmap(smooth(change, 3, 1.28))@h
        required = near*(.0035-self.gap(w, hand, axis)).clamp(0., .17)
        push = torch.maximum(required, smooth(required, 3, 1.33))
        q = self.move(q, axis*self.sign, .51*push.expand_as(w[..., :1]), hand)
        w, h = self.arms(q)
        rest = near*(.003-self.gap(w, h, axis)).clamp(0., .085)
        return self.move(q, axis*self.sign, .53*rest.expand_as(w[..., :1]), h)

    def bilateral(self, q, blend):
        return self.clearance(super().bilateral(q, blend), blend)
