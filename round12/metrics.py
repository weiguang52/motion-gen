"""Predeclared observation-only measures. Nothing here is imported by a sampler."""
import numpy as np

from round1.codec import check, decode201
from round3.metrics import (posture, span, runs, norm, expression, yaw, wrap, geodesic)
from round4.evidence import score as original
from round10.metrics import measure as unilateral
from round11.onset import metrics as shoulder, LIMIT
from .plan import OOD

TURN = 90.
DEEP = -.05
# Use the historical floor pose rules and require a genuine, bounded-height transfer.
MAX_DY = .105
MIN_TRANSFER = .38


def native(obj):
    if isinstance(obj, (np.bool_, np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: native(v) for k, v in obj.items()}
    return obj


def stable(mask):
    return bool(mask[-15:].mean() >= .8 and span(mask) >= 12)


def held(mask, other):
    return bool(mask.mean() >= .90 and mask[-12:].mean() >= .80 and span(other) < 5)


def occurs(j, q, key, mask):
    # R3 closes only interior, one or two frame classification holes.
    ok = mask.copy()
    for a, b in runs(~mask):
        if a > 0 and b < len(ok) and b-a <= 2:
            ok[a:b] = True
    return any(expression(j[a:b], q[a:b], key) for a, b in runs(ok) if b-a >= 18)


def descent(y, high, low, seam):
    check(len(y) == len(high)+1 == len(low)+1, "bad transfer signal")
    ids = np.flatnonzero(low)
    mid = span(((y > .31) & (y < .68))[:ids[0]+1]) if len(ids) else 0
    drop = y[0]-np.median(y[-15:])
    terminal = high[:12].mean() > .55 and stable(low) and drop > MIN_TRANSFER
    ramp = mid >= 4 and np.abs(np.diff(y)).max() < MAX_DY
    return dict(seat_end=bool(stable(low)), initial_high=bool(high[:12].mean() > .55),
                transition=bool(terminal and ramp and seam), middle=int(mid), drop_m=float(drop))


def pose_target(key, phase, signals, entry, posture_ok):
    if phase in ("down", "up"):
        return bool(entry and signals["transition"])
    if key in OOD:
        return None
    return bool(entry and posture_ok and signals["during"] and not signals["other_side"]
                and signals["raw"] and signals["seam"])


def evaluate(x, rig, row, detailed=True):
    key, phase = row["action"], row["phase"]
    n = row["n"]
    check(x.shape == (20+n, 201) and np.isfinite(x).all(), "inconsistent observation")
    kind = "rise" if phase == "up" else "hold" if key in OOD else "express" if phase != "down" else "daily"
    e = original(x, dict(prefix_id=row["prefix"], condition=kind, action=key, future_frames=n), rig)
    c = decode201(x, rig)
    allj = c["joints"].astype(float)
    allq = c["pose_mats"].astype(float)
    j, q = allj[20:], allq[20:]
    prev_low, prev_high, _, _ = posture(allj[:20])
    low, high, feet, _ = posture(j)
    standing = phase in ("single", "multi", "down")
    entry = stable(prev_high if standing else prev_low)
    y = allj[19:, 0, 1]
    target = low if phase in ("down", "seated") else high
    success = held(high, low) if standing else held(low, high)
    if phase in ("down", "up"):
        success = stable(target)
    positions = np.flatnonzero(np.convolve(target.astype(int), np.ones(12, int), "valid") == 12)
    common = key not in OOD and phase not in ("down", "up")
    out = dict(seam=e["seam_ok"], seam_max_m=e["seam_joint_m"], seam_root_m=e["seam_root_m"],
               seam_deg_s=e["seam_deg_s"], entry=entry, posture=success,
               prior_stand=stable(prev_high), prior_floor=stable(prev_low),
               high=high.mean(), low=low.mean(), high_tail=stable(high), low_tail=stable(low),
               hip_end_m=e["terminal_hip_m"], target_frame=int(positions[0]) if len(positions) else None,
               jump_m=np.max(abs(np.diff(y))), yaw=e["yaw_max_deg"], end_yaw=e["yaw_deg"],
               turns=e["yaw_max_deg"] > TURN, low_foot_m=float(feet.min()), legacy=e["continuous_success"])
    if phase == "down":
        out.update(descent(y, high, low, out["seam"]))
    elif phase == "up":
        out.update(transition=bool(e["continuous_success"]), middle=e["middle_frames"])
    elif common:
        out.update(raw=e["action_ok"], during=occurs(j, q, key, target),
                   other_side=bool(e.get("wrong_only") or e.get("both_sides")))
        if key.endswith(("_l", "_r")):
            more = unilateral(x[20:, 75:135], rig, key)
            out["complete"] = bool(more["full"] if key.startswith("wave") else more["single"])
    if phase in ("multi", "single") or key in OOD:
        # original() provides common seam/yaw only for these rows.
        out.pop("legacy")
    out["task"] = pose_target(key, phase, out, entry, success)
    out["structure"] = bool(entry and success and out["seam"] and out.get("transition", True))
    if detailed:
        out["shoulder"] = shoulder(allq[18:], allj[18:])
        ref = allj[19:20]
        out["travel_m"] = float(norm((j[:, 0]-ref[:, 0])[:, [0, 2]]).max())
        out["wrist_excursion_m"] = float(norm(j[:, 20:22]-j[:, 9:10]-(ref[:, 20:22]-ref[:, 9:10])).max())
        out["lower_deg"] = float(geodesic(q[:, [1, 2, 4, 5, 7, 8]], allq[19:20, [1, 2, 4, 5, 7, 8]]).max())
    return native(out)


def risk(a, mesh):
    arm = a["shoulder"]
    return dict(onset=arm["release"] > LIMIT, internal=arm["peak"] > LIMIT,
                shoulder_any=max(arm["join"], arm["peak"]) > LIMIT,
                feet=mesh["feet5"] > 0, hands=mesh["hands5"] > 0, turn=a["turns"], seam=not a["seam"])


def chain_turn(orientations):
    # Use a single origin. Summing wrapped segment peaks is invalid.
    angles = yaw(np.concatenate(orientations))
    return float(np.abs(wrap(angles-angles[0])).max())
