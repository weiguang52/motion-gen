"""Research prefix support controller, inside the original 16 Euler updates."""
import torch
from round3.intent import GENERIC, CHANGE, EXPRESS, QUIET
from round4.geometry import relative
from round6.palm import window
from round6.plane import rot
from round6.reach import horizontal_constraint
from round8.balance import support as heading_control
from round8.boundary import alignment
from round11.release import Boundary
from .balance import stand
from .body import Body
from .route import DESCEND, ASCEND, STAND, FLOOR, STAY, FREE, keep_direction
from .transfer import gather, pace, support, residual, smooth_transfer, settle, entry


def pack(pos, q, rest):
    pose = torch.cat((pos-rest[0], q[..., :2].flatten(-3)), -1)
    return torch.cat((pose, relative(pose, rest)), -1)


def use(gate, new, old):
    return torch.where(gate[:, None, None], new, old)


class Endpoint:
    """One static control graph shared by all support states."""
    def __init__(self, field, device, capture=False):
        self.base = field
        self.body = Body().to(device).eval()
        self.trace = (torch.empty((1, 361, 201), device=device) if capture else None)

    def __getattr__(self, key):
        return getattr(self.base, key)

    def project(self, y, prev, n, standing, down, up, heading, kind, omit=(), *, seated=None, free_stand=None):
        """The optional tuple of disabled constraints is used by offline audit only."""
        plane = self.head.plane
        rest, body = plane.rest, self.body
        t = torch.arange(y.shape[1], device=y.device)[None]
        transfer = down | up
        prev_q = rot(prev)
        base = prev[..., :3]+rest[0]
        if "pace" not in omit:
            y = use(down, pace(y, prev, n), y)
        history = torch.cat((prev, y), 1)
        # CHANGE in the contact head also smooths the entire transfer,
        # flattening a short flight. Opt into its hand corrections only.
        # This local mask never enables standing IK or floor-gap closure.
        if free_stand is None:
            free_stand = torch.zeros_like(standing)
        hands = torch.where(free_stand, EXPRESS, kind)
        if "contact" in omit:
            pos, q = self.head.bandwidth(history, hands == CHANGE)
            out = pack(pos+rest[0], q, rest)
        else:
            out = self.head(history, hands)
        out = horizontal_constraint(y, out, hands, rest)
        if "window" not in omit:
            out = window(out, prev, hands, plane, n)
        # Suppress incremental lean on holds. Heading correction respects
        # explicit rotation requests and is never used to level a standing pose.
        out = heading_control(out, prev, n, heading & transfer, torch.zeros_like(standing), rest)
        q = rot(out)
        level, pos = stand(q, prev_q, base, n, body)
        lowered = support(out[..., :3]+rest[0], q, body, t)
        if "support" in omit:
            lowered = out[..., :3]+rest[0]
        adjusted = smooth_transfer(q, prev_q)
        if "settle" not in omit:
            adjusted = torch.where(down[:, None, None, None, None], settle(adjusted, lowered, body), adjusted)
        pose = torch.where(standing[:, None, None, None, None], level, adjusted)
        location = use(standing, pos, use(down, lowered, out[..., :3]+rest[0]))
        posed = pack(location, pose, rest)
        out = use(standing | transfer, posed, out)
        if "sole" not in omit:
            out = use(standing, out, self.sole.project(out, n))
        if "palm" not in omit:
            out = self.fingers.project(out, prev, n, kind, plane)
        pos = entry(out[..., :3]+rest[0], base, t)
        # A transfer has support at both ends. Seated expressions require
        # an identified floor support. Free motions and jumps are excluded.
        grounded = transfer if seated is None else transfer | (seated & (kind==EXPRESS))
        if "surface" not in omit or "gap" not in omit:
            pos = residual(pos, rot(out), body, base, prev_q, t, transfer,
                           grounded=grounded if "gap" not in omit else None,
                           surface="surface" not in omit)
        # All channels after 135 are pelvis-relative.
        revised = torch.cat((pos-rest[0], out[..., 3:]), -1)
        out = use(transfer | free_stand | ((kind==EXPRESS) & ~standing), revised, out)
        return out

    def terminal(self, x, v, aux, mu, std, keep):
        ref, _, _, release, express, quiet, _, _, conf, standing, n, heading, targets = aux
        down, up, seated, free_stand = targets.unbind(-1)
        t = torch.arange(180, device=x.device)[None]
        scale = torch.where(keep, std, 0.)
        raw = x[:, :180]+v[:, :180]/16.
        prev = ref*scale+mu
        y = gather(raw, t.minimum(n[:, None]-1))*scale+mu
        y = alignment(y, prev, n, conf, mu)
        kind = torch.where(quiet[:, 0], QUIET, (express[:, 0] | standing).long()*EXPRESS)
        # The inherited release flag only denotes a *seated* CHANGE.
        # Carry the standing free bit separately: no ODE height guidance,
        # but do apply the entry boundary and one-sided surface guards.
        kind = torch.where(release[:, 0] | down | up | free_stand, CHANGE, kind)
        out = self.project(y, prev, n, standing, down, up, heading, kind, seated=seated,
                           free_stand=free_stand)
        if self.trace is not None:
            self.trace.copy_(torch.cat((prev, y, out), 1))
        enabled = (t<n[:, None]) & (kind[:, None]!=GENERIC)
        endpoint = torch.where(keep, (out-mu)/std, 0.)
        change = torch.where(enabled[..., None], (endpoint-raw)*16., 0.)
        return torch.cat((v[:, :180]+change, v[:, 180:]), 1)


class Controller(Boundary):
    """Keep R11 b18, adding the same intrinsic bridge to both transfer directions."""
    def __init__(self, base, capture=False):
        super().__init__(Endpoint(base.field, base.part.device, capture), base.horizon, base.incoming)

    def conditions(self, clean, valid, plans, sentence, strength=1.):
        aux, ctx = self.field.conditions(clean, valid, plans, sentence, strength)
        targets = torch.tensor([[p.direction==DESCEND, p.direction==ASCEND,
                                 p.state==FLOOR and p.direction==STAY,
                                 p.state==STAND and p.direction==FREE] for p in plans],
                               device=clean.device, dtype=torch.bool)
        redundant = torch.tensor([p.redundant and p.state==STAND and p.kind==QUIET for p in plans],
                                 device=clean.device, dtype=torch.bool)
        carry = torch.tensor([keep_direction(p) for p in plans], device=clean.device, dtype=torch.bool)
        blend = aux[1]
        # A redundant stand-up uses the current support, with a quiet torso.
        active = aux[4][:, :1] | aux[9][:, None] | targets[:, :2].any(-1, keepdim=True) | targets[:, 3:4]
        select = active[..., None] & self.mask
        arm = torch.where(select, 0., blend[..., 75:135])
        free = torch.cat((blend[..., :75], arm, blend[..., 135:]), -1)
        free = torch.where(redundant[:, None, None], .96+.04*free, free)
        standing = aux[9] | redundant
        return (aux[0], free, *aux[2:9], standing, aux[10], carry, targets,
                clean[:, -2:, 75:135], select), ctx

    def velocity(self, raw, x, t, aux, mu, std, keep, rest):
        return self.field.velocity(raw, x, t, aux[:-3], mu, std, keep, rest)
