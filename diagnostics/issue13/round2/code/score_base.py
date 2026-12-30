"""Issue #13. Frozen #198 high-wrist test, plus descriptive checks."""

from common import *
import csv, collections
from round3.metrics import posture, geodesic, smooth, expression
from round1.codec import decode201
from round11.onset import metrics as shoulder
from round5.recheck import from_npy
from round5.rig import rebase
from round12.histories import rigs
from round7.protocol import proximity
from round12.metrics import held


def excursion(y, threshold=8):
    lo = hi = None
    sign = 0
    n = 0
    for t in y:
        lo = min(lo, t) if lo is not None else t
        hi = max(hi, t) if hi is not None else t
        if sign <= 0 and t - lo >= threshold:
            sign = 1
            hi = t
            n += 1
        elif sign >= 0 and hi - t >= threshold:
            sign = -1
            lo = t
            n += 1
    return n


def longest(mask):
    ids = np.where(mask)[0]
    return max(np.split(ids, np.where(np.diff(ids) > 1)[0] + 1), key=len)


def span(mask):
    return len(longest(mask))


def wrist(x, v, k, rot):
    n = len(x)
    w = x[:, 20 + k] - x[:, 16 + k]
    h = w[:, 1] * 100
    y = np.convolve(np.pad((w * v).sum(1) * 100, 2, mode="edge"), np.ones(5) / 5, "valid")
    ix = longest(h >= -15)
    mid = y[ix]
    u = x[:, 16 + k] - x[:, 18 + k]
    t = x[:, 20 + k] - x[:, 18 + k]
    angle = np.degrees(
        np.arccos(np.clip((u * t).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(t, axis=1), -1, 1))
    )
    # shoulder axis in the horizontal plane; perpendicular depth ignores heading sign
    depth = 100 * np.abs(v[:, 0] * w[:, 2] - v[:, 2] * w[:, 0])
    lateral = (np.abs(y) >= 40) & (depth < 25) & (angle >= 145) & (h >= -15)
    last = longest((h >= -15) & (np.arange(n) >= 2 * n // 3))
    end = bool(h[-1] <= -35)
    legs = excursion(mid)
    peak = float(h.max())
    ww = float(np.ptp(mid)) if len(ix) else 0
    # Geodesic angle at wrist relative to first high sample, also include rotation changes.
    r = rot[:, 20 + k].astype(float)
    gd = lambda a, b: np.degrees(np.arccos(np.clip(((a * b).sum(axis=(-1, -2)) - 1) / 2, -1, 1)))
    rot_arc = float(gd(r[ix[1:]], r[ix[:-1]]).sum()) if len(ix) > 1 else 0
    return dict(
        legs=legs,
        legs6=excursion(mid, 6),
        legs10=excursion(mid, 10),
        wave=int(legs >= 3),
        lower=int(end),
        both=int(legs >= 3 and end),
        end_cm=round(h[-1], 3),
        peak_cm=round(peak, 3),
        width_cm=round(ww, 3),
        high_frames=len(ix),
        onset=int(ix[0]) if len(ix) else -1,
        last_high=int(ix[-1]) if len(ix) else -1,
        last10_low=int(np.all(h[-10:] <= -35)),
        late_legs=excursion(y[last]),
        sustain=int(legs >= 3 and excursion(y[last]) >= 2),
        lateral_straight_frames=span(lateral),
        side_hold=int(span(lateral) >= 15),
        elbow_deg=round(float(np.median(angle[ix])), 2) if len(ix) else "",
        wrist_arc_deg=round(rot_arc, 2),
        end_last10_cm=round(float(np.median(h[-10:])), 2),
    )


def assess(d, q, n):
    x = d["motion"][0].transpose(2, 0, 1).astype(float)
    r = d["local_rot_mats"][0]
    assert (
        r.shape == (n, 22, 3, 3)
        and np.isfinite(r).all()
        and np.max(abs(r @ r.transpose(0, 1, 3, 2) - np.eye(3))) < 0.001
    )
    v = x[:, 17] - x[:, 16]
    v[:, 1] = 0
    v /= np.linalg.norm(v, axis=1)[:, None]
    side = int("right" in prompts[q])
    a = wrist(x, v, side, r)
    b = wrist(x, v, 1 - side, r)
    low, high, feet, _ = posture(x)
    state = low if q.startswith("F") else high
    return dict(
        side="R" if side else "L",
        **a,
        opp_legs=b["legs"],
        opp_peak_cm=b["peak_cm"],
        opp_wave=b["wave"],
        wrong_only=int(b["wave"] and not a["wave"]),
        both_wave=int(a["wave"] and b["wave"]),
        pose_frac=round(float(state.mean()), 4),
        pose_all=int(state.all()),
        foot_min_cm=round(float(feet.min()) * 100, 2),
        pelvis_dy_cm=round(float(np.ptp(x[:, 0, 1])) * 100, 2)
    )


def csvout(f, rows):
    with open(D / f, "w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def physical(x, rig, meta):
    c = decode201(x, rig)
    j, r = c["joints"].astype(float), c["pose_mats"].astype(float)
    dist = np.linalg.norm(j[20] - j[19], axis=-1)
    angle = geodesic(r[20:23], r[19:22]) * 30
    seam = angle.max() <= 720 and dist.max() <= 0.16 and dist[0] <= 0.085
    a = shoulder(r[18:], j[18:])
    peak = max(a["join"], a["peak"])
    depth = float(meta["future_mesh_min_m"])
    assert np.isfinite([peak, angle.max(), depth, dist.max()]).all()
    assert abs(dist[0] - meta["seam_root_m"]) < 0.0003 and abs(dist.max() - meta["seam_max_m"]) < 0.0003
    return (
        dict(
            seam_fail=int(not seam),
            seam_deg_s=round(angle.max(), 3),
            joint_cm=round(dist.max() * 100.0, 4),
            root_cm=round(dist[0] * 100.0, 4),
            shoulder_fail=int(peak > 1000.0),
            shoulder_deg_s=round(peak, 3),
            deep=int(depth < -0.05),
            min_cm=round(100.0 * depth, 4),
        ),
        j[20:],
        r[20:],
    )


def task_family(q):
    if q in {"P4", "L4", "P5", "L5"}:
        return "end"
    if q in {"P1", "L1", "P2", "L2", "P3", "L3"}:
        return "greeting"
    if q in {"SR", "SL", "FSR", "FSL"}:
        return "sustain"
    if q in {"GR", "GL", "FGR", "FGL"}:
        return "legacy_greet"
    if q in {"FTR", "FTL"}:
        return "floor_end"
    if q.startswith(("FK", "K")):
        return "floor_core" if q.startswith("F") else "stand_core"
    return "side" if q[0] in "AE" else "front"


def direction(j, r, right):
    # Chest frame. Left is +X and forward is +Z in the canonical rig.
    p = smooth((j - j[:, 9:10]) @ (r[:, 0] @ r[:, 3] @ r[:, 6] @ r[:, 9]))
    z = p[:, 20:22] - p[:, 16:18]
    side = z[:, :, 0] * np.array([1.0, -1.0])
    forward = z[:, :, 2]
    y = z[:, :, 1]
    over = (np.linalg.norm(z, axis=-1) > 0.385) & (y > -0.205) & (y < 0.32)

    def test(u, v):
        valid = (
            (u[:, right] > 0.275)
            & (u[:, right] > abs(v[:, right]))
            & (u[:, right] - u[:, 1 - right] > 0.11)
        )
        return span(over[:, right] & valid)

    return dict(
        forward_frames=test(forward, side),
        outward_frames=test(side, forward),
        forward_cm=round(100 * forward[:, right].max(), 2),
        outward_cm=round(100 * side[:, right].max(), 2),
    )
