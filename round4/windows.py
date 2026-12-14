"""Construct 30 Hz training windows without modifying history or grafting a new ending."""
import hashlib

import numpy as np
from scipy.spatial.transform import Rotation

from round1.codec import body, check, decode201, encode201
from round3.compose import H
from round3.metrics import posture

EXPRESS = ("implicit", "explicit")
RISE = ("rise", "rise_pair")
POOLS = EXPRESS + RISE + ("still_pair",)
CYCLIC = ("wave_l", "wave_r", "shake", "nod", "clap")


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f4").tobytes()).hexdigest()


def durations(ids):
    """Use a shared grid per parent, including both endpoints and all interior integers."""
    return {sid: (90, 91+i % 89, 91+(i+44) % 89, 180) for i, sid in enumerate(sorted(set(ids)))}


def resample(x, rest, times):
    """Geodesic SO(3) interpolation and linear translation; rebuild every dependent XYZ."""
    v = decode201(x, rest)
    t = np.asarray(times, dtype=float)
    check(t.ndim == 1 and t.min() >= H-1 and t.max() <= len(x)-1+1.e-7, "out of bounds")
    a = np.minimum(t.astype(int), len(x)-2)
    b = a+1
    w = (t-a)[:, None]
    p, r = v["transl"], v["pose_mats"].astype(float)
    delta = Rotation.from_matrix((r[b] @ r[a].swapaxes(-1, -2)).reshape(-1, 3, 3))
    log = delta.as_rotvec().reshape(len(t), 22, 3)*w[:, None]
    q = Rotation.from_rotvec(log.reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3) @ r[a]
    y = encode201(body(q, p[a]+w*(p[b]-p[a]), rest))
    return np.concatenate((x[:H], y))


def gestures(x, rest, n, action):
    """Keep the approach; replay only cyclic phrases with a long duration gap."""
    span = len(x)-H
    lead = min(18, span//2)
    d = np.arange(1, n+1)
    u = np.maximum(0., d-lead)/(n-lead)
    cycle = action in CYCLIC and n-lead >= 2.65*(span-lead)
    if cycle:
        # Forward / return / forward on the continuous rotation curve.
        # The endpoints have zero speed. No mirroring and no join across donors.
        u = .5-.5*np.cos(3*np.pi*u)
    a = np.where(d <= lead, d, lead+(span-lead)*u)
    return resample(x, rest, H-1+a), ("cyclic" if cycle else "retimed_gesture")


def complete(x, rest):
    j = decode201(x, rest)["joints"]
    _, high, _, _ = posture(j[H:])
    last = j[-15:, 0]
    return bool(high[-15:].mean() >= .8 and np.ptp(last[:, 1]) <= .07
                and np.linalg.norm(last[-1]-last[0]) <= .13
                and np.median(last[:, 1])-j[H-1, 0, 1] > .38)


def rise(x, rest, n, first_stand):
    """Prefer a stable original interval. Otherwise remap the entire complete rise."""
    if n+H <= len(x) and n >= first_stand+15 and complete(x[:H+n], rest):
        return x[:H+n].copy(), "native"
    # For a slow original, retain at least 15 terminal frames rather than
    # truncating the last part of the transition. No repeated still frames.
    source = len(x)-H
    pivot = min(first_stand, source-15)
    dest = min(n-15, round(n*pivot/source))
    check(0 < pivot < source and 0 < dest < n, "invalid standing boundary")
    t = np.interp(np.arange(1, n+1), [0, dest, n], [0, pivot, source])
    return resample(x, rest, H-1+t), "retimed_rise"


def augment(row, x, rest, n, info=None):
    check(90 <= n <= 180 and row["prefix"] == H and len(x) >= row["frames"], "invalid length")
    k = row["pool"]
    if k in RISE:
        check(info["id"] == row["id"] and info["source_group"] == row["group"]
              and info["original"] == row["frames"]-H and info["paired"] == (k == "rise_pair"),
              "unmatched recording")
        y, mode = rise(x, rest, n, info["first_stand"])
    elif k in EXPRESS:
        check(row["derived"] and row["paired"] == row["parents"][0], "gesture provenance")
        y, mode = gestures(x, rest, n, row["action"])
    else:
        check(k == "still_pair" and row["derived"], "unexpected augmentation")
        y = x[np.minimum(np.arange(n+H), H-1)]
        mode = "derived_still"
    check(y.shape == (H+n, 201) and np.isfinite(y).all() and np.array_equal(y[:H], x[:H]),
          "history or numeric drift")
    return y, mode
