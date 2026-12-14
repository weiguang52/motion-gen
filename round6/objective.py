"""Differentiable contact and angular objectives. All input samples are at 30 Hz."""
import math
import torch
from torch.nn import functional as F

from round3.intent import CHANGE
from round4.objective import average, penalties
from .plane import rot


def excess_rate(q, threshold_deg_s=540.):
    """Chord of the rotation geodesic. Avoid acos gradients near identity."""
    chord = torch.linalg.vector_norm((q[:, 1:]-q[:, :-1]).flatten(-2), dim=-1)/math.sqrt(2)
    return F.relu(chord-2*math.sin(math.radians(threshold_deg_s)/60.))


def joint_hinge(y, floor, mask, scale=.035):
    return average(F.relu((floor-y)/scale), mask)


def objective(model, x, kind):
    # One history frame, then real finite proposals of equal duration; no padding.
    root, q, move = model.revise(x, kind)
    r, h = rot(x), root[..., 1]
    fk = model.plane
    rise = (kind == CHANGE)[:, None]
    q0, h0 = r[:, 1:], x[:, 1:, 1]
    before, _, hand0 = fk.arms(q0, h0)
    now, _, hand = fk.arms(q, h)
    leg0, leg = fk.lower(q0, h0), fk.lower(q, h)
    # Use the worse wrist height in either rig. A ground contact may not be
    # "repaired" by teaching a hand in the air or translating the entire skeleton.
    wrist = now[..., 3, :].amin(-1)
    w0 = before[..., 3, :].amin(-1)
    near = (w0 < .20) | (hand0 < .12)
    all_hands = torch.ones_like(near)
    wrist_floor = joint_hinge(wrist, .024, all_hands)
    hand_floor = joint_hinge(hand, -.005, all_hands)
    elbow = joint_hinge(now[..., 2, :].amin(-1), .024, all_hands)
    leg_floor = joint_hinge(leg[..., 1, :].amin(-1), .04, rise[..., None])
    pelvis = joint_hinge(h+fk.rest[0, 1], .085, rise)
    ankle = leg[..., 2:4, 0].flatten(-2)
    ankle0 = leg0[..., 2:4, 0].flatten(-2)
    below, above = penalties(ankle, ankle0, rise.expand_as(h))
    # Wrist near the ground is evidence for support, not a force annotation.
    # Permit release as soon as the input arm lifts away.
    supporting = (w0 < .085) & (hand0 < .045)
    contact = average(F.relu(hand-.028) + .35*F.relu(wrist-.13), supporting)/.035
    fidelity = average(move.square(), near[..., None, None])
    delta = move[:, 1:]-move[:, :-1]
    unload = average(delta.square(), (near[:, 1:] | near[:, :-1])[..., None, None])
    # Include the join, excluding all earlier frames. Limit both short peaks
    # and high-frequency changes, without freezing the full-body transfer.
    joined = torch.cat((r[:, :1], q), 1)
    step = torch.diff(torch.cat((x[:, :1, 1], h), 1), dim=1)
    angular = excess_rate(joined)
    speed = average(F.relu(step.abs()*30.-1.38).square(), rise)
    accel = average((torch.diff(step, dim=1)*30.).square(), rise)
    peak = average(angular.amax((1, 2)).square(), rise[:, 0])
    turn = average(angular.square(), rise[..., None])
    pose = average((q[..., :16, :, :]-q0[..., :16, :, :]).square(), rise[..., None, None, None])
    translation = average((root-x[:, 1:, :3]).square(), rise[..., None])
    values = dict(wrist=wrist_floor, hand=hand_floor, knee=leg_floor, pelvis=pelvis,
                  elbow=elbow, foot=below, lift=above, support=contact, range_cost=fidelity,
                  unloading=unload, speed=speed, accel=accel, angular=turn, peak=peak,
                  pose=pose, translation=translation)
    total = (wrist_floor*3. + hand_floor*1.5 + elbow*.60 + leg_floor + pelvis +
             .45*below + .35*above + .20*contact + .70*fidelity + 3.*unload +
             1.3*speed + .19*accel + 45.*turn + 1.4*peak + 6.*pose + 12.*translation)
    return total, {k: v.detach() for k, v in values.items()}
