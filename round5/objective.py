"""Offline-only distillation. The teacher never appears in the inference sampler."""
import torch
from torch.nn import functional as F

from round1.adapter import masked_loss
from round3.intent import GENERIC
from round3.objective import losses
from round4.control import isolated, velocity_target
from round4.geometry import feet
from round4.objective import anchoring, average, huber, penalties

FIELDS = ("velocity", "edge_velocity", "edge_position", "teacher", "raw_fit", "support",
          "gesture", "penetration", "clearance", "elevation", "upper_teacher", "phase",
          "salience", "support_old_gain", "teacher_rows", "rise_frames", "upper_rows",
          "local_elements", "phase_rows")
COUNTS = 5


def local_velocity(raw, teacher, active, express, conditional, parts):
    # XYZ is redundant. Restrict this loss to native parent-local rotations only.
    index = torch.arange(raw.shape[-1], device=raw.device)
    mask = active & (parts >= 2) & (index < 135)
    mask = mask & (express & conditional[:, None])[..., None]
    return average((raw-teacher.detach()).square(), mask), mask


def spectral_loss(coeff, logits, target, parts, usable, conditional):
    selected = usable & conditional[:, None]
    flag = F.binary_cross_entropy_with_logits(logits, parts, reduction="none")
    mask = selected[:, 1:2, None] & parts.bool().repeat_interleave(6, -1)[:, None]
    # Keep phase loss independent of the number of active arms.
    loss = average((coeff-target).square(), mask)
    return loss, average(flag, selected[:, :1]), selected[:, 1].sum().float()


def forward(pack, stream, b, ad):
    batch, ctx, xy, mode, items = pack
    z, t, valid, emb = batch
    x, target, mask = xy
    lengths, kinds, state, groups = mode
    # Distinct autocast scopes. LoRA and support hooks are inactive for this call.
    with torch.no_grad(), b.precision(), torch.autocast("cuda", dtype=torch.bfloat16):
        teacher = b.predict(*batch).float()
    with b.precision(), ad.enabled(*ctx), torch.autocast("cuda", dtype=torch.bfloat16):
        raw = b.predict(*batch).float()
    cache = ad.reference(ctx[0], *mode)
    ref, blend, _, release, expressive, quiet = cache
    predicted, elevation = ad.velocity(raw, z, t, cache, stream.mu, stream.std,
                                       stream.active, stream.rest)
    full = valid & mask.all(-1)
    complete = (full | ~valid).all(1) & (lengths == 0)
    general = complete & (kinds == GENERIC)
    active = mask & stream.active
    pred = isolated(predicted, teacher, complete)
    main, detail = losses(pred, target, x, z, t, mask, lengths, valid, stream)
    teacher_loss = anchoring(raw, teacher, active, general)
    raw_fit = masked_loss(raw, target, active)
    support_mask = (expressive | quiet)[..., None] & (ad.part == 0) & active
    support = average((pred-target).square(), support_mask)
    with torch.no_grad():
        old = raw+blend*(velocity_target(ref, z, t)-raw)
        old_support = average((old-target).square(), support_mask)
    gesture = average((raw-target).square(), expressive[..., None] & (ad.part >= 2) & active)
    cond = (emb[0] != stream.unconditional).flatten(1).any(-1)
    local, kd = local_velocity(raw, teacher, active, expressive, cond, ad.part)
    labels, parts, seen, words = stream.auxiliary(items)
    coeff, logits, _, _ = ad.articulation(emb[0], words)
    phase, gates, phase_rows = spectral_loss(coeff, logits, labels, parts, seen, cond)

    est = torch.where(active, z+(1.-t[:, None, None])*pred, 0.)*stream.std+stream.mu
    truth = torch.where(active, x, 0.)*stream.std+stream.mu
    eligible = full & (release | expressive | quiet)
    below, above = penalties(feet(est, stream.rest), feet(truth, stream.rest), eligible)
    rise = full & release
    height = average(huber((elevation-truth[..., 1])/.10)
                     +huber((ad.height(truth)-truth[..., 1])/.10), rise)
    total = (main + .65*teacher_loss + .20*raw_fit + .22*support + .15*gesture
             + .04*below + .035*above + .04*height + 2.5*local + .7*phase + .15*gates)
    info = torch.stack((*detail[:3], teacher_loss, raw_fit, support, gesture, below, above,
                        height, local, phase, gates, old_support, general.sum().float(),
                        rise.sum().float(), kd.flatten(1).any(-1).sum().float(),
                        kd.sum().float(), phase_rows))
    return total, info.detach()
