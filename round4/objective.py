"""Masked objectives, always using the same x_t, level, text dropout and valid positions."""
import torch
import torch.nn.functional as F

from round1.adapter import masked_loss
from round3.intent import GENERIC
from round3.objective import losses
from .control import isolated
from .geometry import feet

FIELDS = ("velocity", "edge_velocity", "edge_position", "teacher", "raw_fit", "support",
          "gesture", "penetration", "clearance", "elevation", "teacher_rows", "rise_frames")


def average(x, mask):
    m = mask.expand_as(x)
    return torch.where(m, x, 0.).sum()/m.sum().clamp_min(1)


def huber(x):
    return F.smooth_l1_loss(x, torch.zeros_like(x), reduction="none")


def anchoring(student, teacher, mask, general):
    """Crucially the loss sees the uncensored student even when the main path bypasses it."""
    return average((student-teacher.detach()).square(), mask & general[:, None, None])


def penalties(foot_y, reference_y, eligible):
    # Penalize every joint below zero. Penalize excess lift only relative to a
    # labeled reference with a supporting foot. Never penalize an airborne jump.
    penetration = average(F.relu(-foot_y)/.05, eligible[..., None])
    expected = reference_y.amin(-1)
    clearance = F.relu(foot_y.amin(-1)-expected-.025)/.05
    return penetration, average(clearance, eligible & (expected < .12))


def forward(pack, stream, b, ad):
    batch, ctx, xy, mode, _ = pack
    z, t, valid, _ = batch
    x, target, mask = xy
    lengths, kinds, state, groups = mode
    # Disjoint autocast scopes prevent reusing a cached no-grad student parameter.
    with torch.no_grad(), b.precision(), torch.autocast("cuda", dtype=torch.bfloat16):
        teacher = b.predict(*batch).float()
    with b.precision(), ad.enabled(*ctx), torch.autocast("cuda", dtype=torch.bfloat16):
        raw = b.predict(*batch).float()
    cache = ad.reference(ctx[0], *mode)
    _, _, _, release, expressive, quiet = cache
    predicted, elevation = ad.field(raw, z, t, cache, teacher, stream.mu, stream.std,
                                    stream.active, stream.rest)
    full = valid & mask.all(-1)
    complete = (full | ~valid).all(1) & (lengths == 0)
    # Local supervision is never a teacher example; replay must be uncensored.
    general = complete & (kinds == GENERIC)
    active = mask & stream.active
    pred = isolated(predicted, teacher, complete)
    main, detail = losses(pred, target, x, z, t, mask, lengths, valid, stream)
    teacher_loss = anchoring(raw, teacher, active, general)
    raw_fit = masked_loss(raw, target, active)
    d = (pred-target).square()
    support = average(d, (expressive | quiet)[..., None] & (ad.part == 0) & active)
    gesture = average((raw-target).square(), expressive[..., None] & (ad.part >= 2) & active)
    xhat = z+(1.-t[:, None, None])*pred
    est = torch.where(active, xhat, 0.)*stream.std+stream.mu
    truth = torch.where(active, x, 0.)*stream.std+stream.mu
    eligible = full & (release | expressive | quiet)
    below, above = penalties(feet(est, stream.rest), feet(truth, stream.rest), eligible)
    rise = full & release
    height = average(huber((elevation-truth[..., 1])/.10)
                     +huber((ad.height(truth)-truth[..., 1])/.10), rise)
    total = (main + .65*teacher_loss + .20*raw_fit + .22*support + .26*gesture
             + .04*below + .035*above + .04*height)
    info = torch.stack((*detail[:3], teacher_loss, raw_fit, support, gesture, below, above,
                        height, general.sum().float(), rise.sum().float()))
    return total, info.detach()
