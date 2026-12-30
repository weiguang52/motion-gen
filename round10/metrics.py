"""Offline wrist diagnostics in a thorax frame. These functions never run in the model."""
import numpy as np
from scipy.signal import find_peaks

from round1.codec import check
from .curation import runs, arms, extent


def longest(valid, bridge=0):
    return max((b-a for a, b in runs(valid, bridge)), default=0)


def trace(x, rest, action):
    # Local shoulder-to-wrist vector; same basis as the decoded thorax.
    side = int(action.endswith("_r"))
    w, fore, _ = arms(x, np.ones(10), rest)
    arm = w[:, side].copy()
    arm[:, 0] *= 1-2*side
    return arm, fore[:, side]


def wave(arm, fore):
    high = (arm[:, 1] > -.073) & (fore[:, 1] > -.016)
    bouts = runs(high, 4)
    a, b = max(bouts, key=lambda ab: ab[1]-ab[0], default=(0, 0))
    u = arm[a:b]
    if len(u) < 12:
        return dict(raised=b-a, width=0., turns=0, half=0., lateral=0., high_freq=None,
                    full=False, sweep=0., quick=False)
    x = u[:, 0]
    dx = np.diff(u, axis=0)
    travel = float(np.linalg.norm(dx, axis=-1).sum())
    lateral = float(np.abs(dx[:, 0]).sum()/max(travel, 1.e-6))
    # Side extrema with a minimum visible excursion. Require genuine turns
    # in the interior or a completed outgoing-and-returning sweep.
    hi, lo = [find_peaks(q, prominence=.08, distance=5)[0] for q in (x, -x)]
    ix = np.sort(np.r_[0, hi, lo, len(x)-1])
    gap = np.diff(ix)
    radius = np.diff(x[ix])
    good = (np.abs(radius) >= .10) & (gap >= 4)
    changes = (radius[1:]*radius[:-1] < 0) & good[1:] & good[:-1]
    count = int(changes.sum())
    sweep = float(np.median(np.abs(radius[good]))) if good.any() else 0.
    half = float(np.median(gap[good])) if good.any() else 0.
    width = extent(x)
    velocity = np.diff(arm[a:b, 0])
    ac = velocity-velocity.mean()
    spectrum = np.abs(np.fft.rfft(ac*np.hanning(len(ac))))**2
    high_power = float(spectrum[np.fft.rfftfreq(len(ac), 1/30) >= 4].sum()/max(spectrum.sum(), 1.e-10))
    complete = (count >= 1 and width >= .195 and sweep >= .145 and 7 <= half <= 35 and lateral >= .55)
    return dict(raised=b-a, width=width, turns=count, half=half, lateral=lateral, sweep=sweep,
                high_freq=high_power, full=bool(complete), quick=bool(count and half < 7))


def valley(v, extended, minimum):
    # Strongest sustained return flanked by two independently extended sections.
    side = np.where(extended, v, -np.inf)
    back = np.minimum(np.maximum.accumulate(side), np.maximum.accumulate(side[::-1])[::-1])-v
    low = np.lib.stride_tricks.sliding_window_view(back, 4).min(axis=1)
    depth = max(0., float(low.max()))
    return depth, depth >= minimum


def point(arm):
    x, y, reach = arm[:, 0], arm[:, 1], np.linalg.norm(arm, axis=-1)
    ok = (x > .275) & (reach > .385) & (y > -.205) & (y < .32)
    # Require five consecutive target frames. A single arm lowering at the end
    # has no later target and is never a repeat.
    target = np.zeros(len(x), bool)
    for a, b in runs(ok):
        if b-a >= 5:
            target[a+2:b-2] = True
    dx, sx = valley(x, target, .115)
    dy, sy = valley(y, target, .15)
    dr, sr = valley(reach, target, .10)
    repeated = sx or sy or sr
    stable = 0
    for a, b in runs(ok, 2):
        pos = arm[a:b]
        if len(pos) >= 5:
            spread = np.linalg.norm(pos-np.median(pos, axis=0), axis=1)
            stable = max(stable, longest(spread < .095, 2))
    return dict(reach=longest(ok, 2), steady=stable, repeated=bool(repeated), pointed=bool(target.any()),
                retreat=dx, dip=dy, retract=dr, single=bool(not repeated and stable >= 18))


def measure(local, rest, action):
    check(len(local) >= 12 and local.shape[-1] == 60 and np.isfinite(local).all(),
          "bad wrist series")
    arm, fore = trace(local, rest, action)
    if action.startswith("wave_"):
        return wave(arm, fore)
    check(action.startswith("point_"), "not a unilateral action")
    return point(arm)


def median(rows, key, factor=1.):
    vals = [r[key] for r in rows if r[key] is not None]
    return round(float(np.median(vals))*factor, 3) if vals else None


def stats(items):
    w = [r for r in items if "turns" in r]
    p = [r for r in items if "repeated" in r]
    out = {}
    if w:
        out["wave"] = dict(n=len(w), full=sum(r["full"] for r in w), quick=sum(r["quick"] for r in w),
             width_cm=median(w, "width", 100), raised=median(w, "raised"), half=median(w, "half"),
             sweep_cm=median(w, "sweep", 100), turns=median(w, "turns"), lateral=median(w, "lateral"),
             high_pct=median(w, "high_freq", 100))
    if p:
        out["point"] = dict(n=len(p), single=sum(r["single"] for r in p),
            reached=sum(r["pointed"] for r in p), repeated=sum(r["repeated"] for r in p),
            hold=median(p, "steady"), reach=median(p, "reach"))
    return out
