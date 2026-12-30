"""Absolute standing equilibrium about two observed ankle anchors, in the velocity field."""
import torch
from torch.nn.functional import normalize
from round6.contact import context_mean, ease
from round6.plane import expmap


def dot(a, b):
    return (a*b).sum(-1, keepdim=True)


def swing(a, b):
    """Shortest rotation from a to b, including a deterministic antipodal fallback."""
    a, b = normalize(a, dim=-1), normalize(b, dim=-1)
    v = torch.cross(a, b, dim=-1)
    r = v.norm(dim=-1, keepdim=True)
    # The vectors are already units. atan2 is well conditioned near 0 and pi.
    seed = (a.abs() == a.abs().amin(-1, keepdim=True)).to(a.dtype)
    # Equal absolute components need a single selected axis.
    seed = seed*(seed.cumsum(-1)==1)
    axis = torch.where(r > 1.e-6, v/r.clamp_min(1.e-6), normalize(torch.cross(a, seed, dim=-1), dim=-1))
    return axis*torch.atan2(r, dot(a, b))


def put(q, index, value):
    return torch.cat((q[..., :index, :, :], value, q[..., index+value.shape[-3]:, :, :]), -3)


def plane_vectors(root):
    left = root[..., :, 0]
    z = left[..., 1]*0.
    up = torch.stack((z, z+1., z), -1)
    left = normalize(left-dot(left, up)*up, dim=-1)
    front = torch.cross(left, up, dim=-1)
    return left, up, front


def support_legs(q, r, pos, offset, root, hip_shift, ankle_goal, pole):
    """Preserve both leg lengths, bend planes and foot world orientation.

    Use the two-segment triangle with the observed knee as the pole. Only human
    hip, knee and ankle rotations are returned, no robot model or trajectory.
    """
    hip, knee, ankle = (pos[..., k:k+2, :] for k in (1, 4, 7))
    a, b = knee-hip, ankle-knee
    reach = ankle_goal-(offset.unsqueeze(-2)+hip_shift)
    length = reach.norm(dim=-1, keepdim=True)
    d = reach/length.clamp_min(1.e-6)
    l1, l2 = a.norm(dim=-1, keepdim=True), b.norm(dim=-1, keepdim=True)
    total = torch.minimum(length, l1+l2-1.e-5).maximum((l1-l2).abs()+1.e-5)
    along = (l1.square()-l2.square()+total.square())/(2.*total)
    side = (l1.square()-along.square()).clamp_min(1.e-8).sqrt()
    old = normalize(ankle-hip, dim=-1)
    bent = a-dot(a, old)*old
    guide = bent+pole.unsqueeze(-2)*(.021*ease((.062-bent.norm(dim=-1, keepdim=True))/.062))
    knee_dir = normalize(guide-dot(guide, d)*d, dim=-1)
    new_a = along*d+side*knee_dir
    new_b = total*d-new_a
    upper = expmap(swing(a, new_a))@r[..., 1:3, :, :]
    lower = expmap(swing(b, new_b))@r[..., 4:6, :, :]
    hip_q = root.unsqueeze(-3).transpose(-1, -2)@upper
    knee_q = upper.transpose(-1, -2)@lower
    foot_q = lower.transpose(-1, -2)@r[..., 7:9, :, :]
    return torch.cat((root.unsqueeze(-3), hip_q, q[..., 3:4, :, :], knee_q, q[..., 6:7, :, :],
                      foot_q, q[..., 9:, :, :]), -3)


def central_offset(j, hip, ankle):
    # Upper mass share .678. Account for each leg's proximal/distal mass
    # before solving for the new knee. All values are pelvis-relative.
    torso = .2485*j[..., 12, :]+.081*j[..., 15, :]
    arms = (.015792*j[..., 16:18, :]+.021328*j[..., 18:20, :]+.01288*j[..., 20:22, :]).sum(-2)
    return (torso+arms+.09153*hip.sum(-2)+.10994*ankle)/.86106


def level(q, body, n, phase, left, up, forward):
    """Reconcile slowly varying pelvic and spinal tilt, keeping local gesture dynamics."""
    correction = expmap(.93*phase*swing(q[..., 0, :, 1], up))
    root = correction@q[..., 0, :, :]
    q = put(q, 0, root.unsqueeze(-3))
    r = body.world(q)
    j = body.relative(r)
    t = torch.arange(q.shape[1], device=q.device)[None]
    valid = (t<n[:, None])[..., None]
    def slow(x):
        mean = (x*valid).sum(1, keepdim=True)/n[:, None, None]
        return .51*mean+.49*context_mean(x, 20, 10.)
    # Tilt is measured in a gravity-referenced frame, not added to the
    # last correction. Keep transient excursions such as a deliberate bend.
    trunk = j[..., 12, :]-j[..., 3, :]
    vector = slow(swing(trunk, up))
    roll, pitch = dot(vector, forward), dot(vector, left)
    tilt = phase*(.91*roll*forward+.80*pitch*left)
    shoulder = normalize(j[..., 16, :]-j[..., 17, :], dim=-1)
    slope = -slow(dot(shoulder, up).clamp(-.99, .99).asin())
    # Share correction between lumbar, mid-back and thoracic links. Limit
    # compensation of intentional asymmetry to a few degrees in the chest.
    upper = tilt+.105*phase*torch.tanh((phase*slope-dot(tilt, forward))/.14)*forward
    local = []
    parent = root
    for k, amount in ((3, .57*tilt), (6, .96*tilt), (9, upper)):
        world = expmap(amount)@r[..., k, :, :]
        local.append(parent.transpose(-1, -2)@world)
        parent = world
    return torch.cat((q[..., :3, :, :], local[0].unsqueeze(-3), q[..., 4:6, :, :], local[1].unsqueeze(-3),
                      q[..., 7:9, :, :], local[2].unsqueeze(-3), q[..., 10:, :, :]), -3)


def stand(q, prior, previous, n, body):
    """Settle towards a balanced absolute reference. Do not integrate successive sway offsets."""
    frame = torch.arange(q.shape[1], device=q.device, dtype=q.dtype)[None, :, None]
    phase = ease((frame+.5)/24.)
    ref = body.world(prior)
    feet = body.relative(ref)
    old_root = prior[..., 0, :, :]
    left, up, front = plane_vectors(old_root)
    left, up, front = (v.expand(*q.shape[:2], 3) for v in (left, up, front))
    chosen = level(q, body, n, phase, left, up, front)
    root = chosen[..., 0, :, :]
    j = body.relative(body.world(chosen))
    center = feet[..., 7:9, :].mean(-2)
    base = .5*(center+feet[..., 10:12, :].mean(-2))
    hip = j[..., 1:3, :]
    # Solve for horizontal balance against measured foot centres. The
    # vertical component is determined by reach, not by a learned arm.
    motion = central_offset(j, hip, center)
    # central_offset has already divided by the movable mass fraction.
    shift = base/.86106-motion
    shift = context_mean(shift, 9, 4.)
    change = .92*dot(shift, left)*left+.61*dot(shift, front)*front
    shift = phase*change*(1.+(change/.29).square().sum(-1, keepdim=True)).rsqrt()
    gaps = .002-(body.low(ref)[..., :2]+previous[..., 1:2])
    anchor = feet[..., 7:9, :]+gaps[..., None]*up.unsqueeze(-2)
    reach = anchor-hip-shift.unsqueeze(-2)
    length = (feet[..., 4:6, :]-feet[..., 1:3, :]).norm(dim=-1)+(feet[..., 7:9, :]-feet[..., 4:6, :]).norm(dim=-1)
    horizon = reach[..., 0].square()+reach[..., 2].square()
    room = ((length-.004).square()-horizon).clamp_min(.04).sqrt()
    limit = (reach[..., 1]+room).amin(-1, keepdim=True)
    settle = .68+.32*ease(frame/5.)
    correction = gaps.amax(-1, keepdim=True)*settle
    vertical = torch.lerp(correction, limit, phase).minimum(limit+.002)
    # On input already below the world plane, first share a short common
    # translation. Converge to distinct ground contacts with a smooth ramp.
    height = torch.lerp(correction, gaps, ease((frame+.3)/16.))
    goal = feet[..., 7:9, :]+height[..., None]*up.unsqueeze(-2)
    delta = shift+vertical*up
    q = support_legs(chosen, ref, feet, delta, root, hip, goal, front)
    return q, previous+delta
