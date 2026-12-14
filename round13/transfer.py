"""Support transfer operators, applied only to the predicted last Euler endpoint."""
import torch
from round6.contact import ease, context_mean
from round6.plane import rot
from round11.release import lift, log_lift, rotation
from .balance import support_legs, plane_vectors


def gather(seq, t):
    return seq.gather(1, t[..., None].expand(-1, -1, seq.shape[-1]))


def pace(x, prev, n):
    """Parameterise the existing motion by a regularised traversal cost.

    Abrupt vertical collapse, simultaneous large local increments and a jump in
    root speed cost more time. Preserve frame count, order and the endpoint.
    The rate has no duration-specific phase or action-dependent parameters.
    """
    t = torch.arange(x.shape[1], device=x.device)[None]
    z = torch.cat((prev, x), 1)
    q = rot(z)
    chord = (q[:, 1:]-q[:, :-1]).square().sum((-2, -1)).amax(-1).sqrt()
    dist = (z[:, 1:, :3]-z[:, :-1, :3]).norm(dim=-1)
    drop = (z[:, 1:, 1]-z[:, :-1, 1]).abs()
    rate = torch.maximum(drop/.018, torch.maximum(dist/.032, chord/.43))
    cost = torch.maximum(rate, context_mean(rate[..., None], 3, 1.6).squeeze(-1)).clamp_min(1.)
    cost = torch.where(t<n[:, None], cost, 0.)
    length = cost.cumsum(1)
    # Sample inside adjacent intervals. The padded portion always repeats the endpoint.
    count = n[:, None]
    cut = (t+1).minimum(count)*(length[:, -1:]/count)
    right = torch.searchsorted(length, cut.contiguous()).minimum(count-1)
    start = length.gather(1, right)-cost.gather(1, right)
    f = ((cut-start)/cost.gather(1, right)).clip(0., 1.)[..., None]
    slow = torch.lerp(gather(z, right), gather(z, right+1), f)
    return torch.where((t+1>=count)[..., None], gather(x, count-1), slow)


def smooth_transfer(q, previous):
    """Suppress isolated rotations without clipping speeds or moving a static limb.

    Local quaternion means use a continuous lift along time. Restrict the
    correction to rapid rotations, including increments away from the seam.
    """
    x = torch.cat((previous[..., 13:22, :, :], q[..., 13:22, :, :]), 1)
    a = lift(x)
    pair = (a[:, 1:]*a[:, :-1]).sum(-1, keepdim=True)
    phase = torch.cat((torch.ones_like(pair[:, :1]), torch.where(pair<0., -1., 1.)), 1)
    a = a*phase.cumprod(1)
    speed = (a[:, 1:]-a[:, :-1]).norm(dim=-1)
    local = torch.nn.functional.max_pool1d(speed.transpose(1, 2), 9, 1, 4).transpose(1, 2)
    gain = ease((local-.083)/.122)
    mean = context_mean(a.flatten(-2), 7, 2.45)[:, 1:].unflatten(-1, (9, 4))
    new = torch.nn.functional.normalize(torch.lerp(a[:, 1:], mean, gain[..., None]), dim=-1)
    adj = rotation(log_lift(torch.where(new[..., :1]<0., -new, new)))
    keep = torch.where((gain>0.)[..., None, None], adj, q[..., 13:22, :, :])
    return torch.cat((q[..., :13, :, :], keep), -3)


def relocate(pos, change):
    return torch.cat((pos[..., :1], pos[..., 1:2]+change, pos[..., 2:3]), -1)


def support(pos, q, body, t):
    """Fit the causal floor plane at feet, shins and pelvis, without moving history."""
    contact = body.low(body.world(q))[..., :4].amin(-1, keepdim=True)
    gap = .003-(contact+pos[..., 1:2])
    # A near-ground contact attracts gently. Do not drag a lifted foot down.
    lift = context_mean(gap.clamp_min(-.014), 5, 2.15)
    delta = torch.maximum(lift, gap-.010)
    return relocate(pos, delta*(.69+.31*ease(t[..., None]/5.)))


def supported_gap(y, t):
    """Only close a sustained air gap when the motion requires contact.

    y is the lowest surface over the entire body before the penetration
    response. Protect that response, the observed seam and brief
    clearance. Never pull any vertex below its ground margin.
    """
    space = (y-.005).clamp(0., .065)
    nearby = context_mean(space, 5, 2.)
    vote = context_mean(ease((y-.006)/.012), 5, 2.)
    # An isolated lift or transient reach should not change the root path.
    active = ease((vote-.35)/.55)*ease(t[..., None]/6.)
    proposal = torch.minimum(space, nearby)*active
    # Largest 1 cm/frame Lipschitz minorant of the proposed shift. Radius 7 spans
    # its 6.5 cm bound and the response can only decrease.
    band = torch.nn.functional.pad(proposal.transpose(1, 2), (7,7), mode="replicate")
    ramp = .01*torch.arange(-7, 8, device=y.device, dtype=y.dtype).abs()
    return (band.unfold(-1, 15, 1)+ramp).amin(-1).transpose(1, 2)


def residual(pos, q, body, prev, prev_q, t, transfer, *, grounded=None, surface=True):
    """Smallest residual after the articulated solves, shared by both transfer directions."""
    y = body.low(body.world(q)).amin(-1, keepdim=True)+pos[..., 1:2]
    h = body.low(body.world(prev_q)).amin(-1, keepdim=True)+prev[..., 1:2]
    # Smooth over an inherited surface defect instead of moving frame 0 of
    # the observed clip. Keep an initial margin for the fixed 11-tap decoder.
    start = ease((7.-t[..., None])/7.)*(-h-.024).clamp(0., .056)
    need = (-.003-y).clamp_min(0.)
    share = (.71+.29*ease(t[..., None]/5.))*need
    lift = torch.maximum(share-.005, context_mean(share, 4, 1.9))
    amount = torch.maximum(lift, start)
    # At the seam the total height increment must respect the input frame.
    difference = pos[..., 1:2]-prev[..., 1:2]
    # Never cap the height of a genuine ascent by a fixed rise per frame.
    # The seam bound only fades in the *correction* during initial contact.
    limit = .056+.060*t[..., None]
    amount = torch.minimum(amount, (limit-difference).clamp_min(0.))
    # A free palm on an existing support is normally handled by the
    # articulated pass alone. Only intervene for a remaining deep defect.
    recovery = context_mean((-.012-y).clamp_min(0.), 4, 1.65)
    recovery = torch.maximum(recovery, (-.022-y).clamp_min(0.))
    extra = torch.where(transfer[:, None, None], amount, recovery)
    if not surface:
        extra = torch.zeros_like(extra)
    if grounded is not None:
        # Use the original clearance. This cannot cancel a lift from
        # negative height, lower just one foot, or touch unknown motions.
        extra = extra-torch.where(grounded[:, None, None], supported_gap(y, t), 0.)
    return relocate(pos, extra)


def entry(position, previous, t):
    """Dissipate an inherited root offset across the boundary, without changing the target."""
    delta = position-previous
    length = delta.norm(dim=-1, keepdim=True).clamp_min(1.e-6)
    room = .045+.042*t[..., None]
    return previous+delta*(room/length).clamp_max(1.)


def settle(q, pos, body):
    """Close the free foot gap when support transfers to the pelvis.

    The ankle follows its original horizontal path. Let a leg that is
    distinctly elevated relative to its partner keep its intended height.
    """
    r = body.world(q)
    j = body.relative(r)
    low = body.low(r)+pos[..., 1:2]
    feet, seat = low[..., :2], low[..., 2:3]
    near = ease((.125-seat)/.11)
    free = (feet-feet.amin(-1, keepdim=True)).clamp_min(0.)
    weight = near*ease((.205-free)/.14)
    adjustment = context_mean((.004-feet)*weight, 4, 1.6)
    root = r[..., 0, :, :]
    vertical = plane_vectors(root)[1]
    goal = j[..., 7:9, :]+vertical.unsqueeze(-2)*adjustment[..., None]
    shifted = support_legs(q, r, j, pos*0., root, j[..., 1:3, :], goal, vertical)
    # Do not disturb the swing phase or rotate the knee of a planted foot.
    gain = ease(adjustment.abs()/.022)
    local = q.clone()
    for i in (1, 4, 7):
        local[..., i:i+2, :, :] = torch.lerp(q[..., i:i+2, :, :], shifted[..., i:i+2, :, :],
                                             gain[..., None, None])
    from round4.geometry import matrices
    return matrices(local[..., :2].flatten(-2))
