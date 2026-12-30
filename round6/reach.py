"""Bound horizontal support drift without introducing a new elbow bend/IK branch."""
import torch
from round3.intent import EXPRESS
from round4.geometry import relative, matrices
from .plane import rot
from .contact import context_mean, ease


def horizontal_constraint(original, revised, kind, rest):
    """Trust the student arm direction, especially when only the fingers are low.

    Clamp the horizontal component of learned support adjustment by applying a
    common trust factor to shoulder and elbow in rotation space. Wrist rotation
    remains free to roll the palm. No change to the transfer or pelvis.
    """
    q0, q1 = rot(original), rot(revised)
    arms = q0[..., 16:20, :, :]
    base = relative(original, rest).unflatten(-1, (22, 3))[..., 20:22, :]
    end = revised[..., 135:].unflatten(-1, (22,3))[..., 20:22, :]
    delta = end-base
    d = (delta[..., 0].square()+delta[..., 2].square()+1.e-7).sqrt()
    wrist = base[..., 1]+original[..., 1:2]+rest[0,1]
    # Near natural contact limit horizontal shifts to 2 cm. Prefer a larger
    # clearance adjustment when the wrist joint itself starts below ground.
    allowance = .02 + .17*ease((.01-wrist)/.095)
    trust = (allowance / d).clamp_max(1.)
    trust = context_mean(trust, 4, 1.7).repeat(1, 1, 2)[..., None, None]
    mixed = arms+trust*(q1[...,16:20,:,:]-arms)
    r = matrices(mixed[..., :2].flatten(-2))
    body = torch.cat((revised[..., :99], r[..., :2].flatten(-3), revised[...,123:]), -1)
    clean = torch.cat((body[..., :135], relative(body,rest)), -1)
    return torch.where((kind==EXPRESS)[:, None, None], clean, revised)
