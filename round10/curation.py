"""Offline local annotations. No generated score, tensor or action label enters a training loss."""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from round1.codec import sha256
from round3.protocol import PACK, write
from round7.bank import parts
from round8.quality import kinematics
from .scan import ARMS, records
from .sources import root


def runs(mask, bridge=0):
    ix = np.flatnonzero(mask)
    if not len(ix):
        return []
    return [(int(r[0]), int(r[-1]) + 1)
            for r in np.split(ix, np.flatnonzero(np.diff(ix) > bridge + 1) + 1)]


def arms(x, m, rest):
    _, p = kinematics(x, m, rest)
    p = gaussian_filter1d(p, 1.25, axis=0)
    return p[:, 8:10] - p[:, 4:6], p[:, 8:10] - p[:, 6:8], p[:, 8:10]


def extent(u):
    return float(np.percentile(u, 95) - np.percentile(u, 5))


def interval(a, b, n, pad, limit=240):
    left, right = max(0, a-pad), min(n, b+pad)
    if right-left > limit:
        left += (right-left-limit)//2
        right = left + limit
    return left, right


def raised(wrist, fore):
    return (wrist[:, 1] > -.07) & (fore[:, 1] > .015)


def wave_events(wrist, fore):
    high = raised(wrist, fore)
    for a, b in runs(high, 5):
        if b-a < 24:
            continue
        w = wrist[a:b]
        lateral = w[:, 0]
        hi, lo = [find_peaks(u, distance=6, prominence=.068)[0] for u in (lateral, -lateral)]
        ix = np.sort(np.r_[lo, hi])
        if len(ix) < 3 or not (len(hi) and len(lo)):
            continue
        changes = np.abs(np.diff(lateral[ix]))
        # Measure only natural, visible side sweeps, not wrist jitter or arm pumps.
        width = extent(lateral)
        step = float(np.median(changes))
        half = float(np.median(np.diff(ix)))
        dh = extent(w[:, 1])
        dz = extent(w[:, 2])
        pace = np.linalg.norm(np.diff(w, axis=0), axis=1)*30.
        speed = float(np.percentile(pace, 95))
        if (high[a:b].mean() < .81 or not .145 <= width <= .81 or
                not .106 <= step <= .82 or not 5.5 <= half <= 30 or speed > 3.7 or
                max(dh, dz) > width*1.48 or w[:, 1].mean() < .025 or
                np.mean(changes > .090) < .7):
            continue
        yield a, b, dict(width=width, sweep=step, half=half, turns=len(ix), speed=speed,
                         vertical=dh, depth=dz)


def point_events(wrist, sign):
    u = wrist[:, 0]*sign
    d = np.linalg.norm(wrist, axis=-1)
    gate = (u > .287) & (d > .401) & (wrist[:, 1] > -.22) & (wrist[:, 1] < .29)
    for a, b in runs(gate, 2):
        if b-a < 14:
            continue
        # A single reach can start before a clip or settle after a short adjustment.
        # Reject oscillating holds and excursions to another target.
        pose = wrist[a:b]
        radius = np.linalg.norm(pose-np.median(pose, axis=0), axis=1)
        jitter = float(np.percentile(radius, 80))
        travel = float(np.median(u[a:b]))
        if jitter > .107 or travel < .31 or np.median(d[a:b]) < .416:
            continue
        start = max(0, a-33)
        if np.min(u[start:a+1]) > travel-.125:
            continue
        if len(find_peaks(u[a:b], prominence=.072, distance=6)[0]) > 1:
            continue
        yield a, b, dict(travel=travel, jitter=jitter, hold=b-a)


def clap_events(hands):
    gap = np.linalg.norm(hands[:, 0]-hands[:, 1], axis=-1)
    closed = find_peaks(-gap, prominence=.045, distance=5)[0]
    ix = closed[gap[closed] < .192]
    if len(ix) < 3:
        return
    for segment in np.split(ix, np.flatnonzero(np.diff(ix) > 29)+1):
        if len(segment) < 3:
            continue
        amplitudes = [gap[i:j+1].max()-.5*(gap[i]+gap[j]) for i, j in zip(segment, segment[1:])]
        excursion, delta = float(np.median(amplitudes)), float(np.median(np.diff(segment)))
        a, b = int(segment[0]), int(segment[-1])+1
        if (.063 < excursion < .235 and 7 <= delta <= 25 and np.percentile(amplitudes, 90) < .335
                and np.median(hands[a:b, :, 1]) > -.075):
            yield a, b, dict(excursion=excursion, gap=float(np.median(gap[segment])),
                             delta=delta, contacts=len(segment))


def flag(x, m, key, rest):
    wrists, fore, hands = arms(x, m, rest)
    k = int(key.endswith("_r"))
    if key.startswith("wave_"):
        return list(wave_events(wrists[:, k], fore[:, k]))
    if key.startswith("point_"):
        return list(point_events(wrists[:, k], 1-2*k))
    if key == "clap":
        return list(clap_events(hands))
    raise ValueError("invalid annotation")


def choices(x, low, row, rest):
    m = parts(ARMS)
    for h in row["hints"]:
        for k in ([0, 1] if h != "clap" else [0]):
            key = h + ("_" + "lr"[k] if h != "clap" else "")
            active = slice(None) if h == "clap" else k
            for a, b, meta in flag(x, m, key, rest):
                pad = 25 if h != "point" else 33
                i, j = interval(a, b, len(x), pad)
                if j-i < 58 or low[i:j, active].any():
                    continue
                if h == "point":
                    w = arms(x[i:j], m, rest)[0][:, k, 0]*(1-2*k)
                    if len(runs(w > .264, 4)) > 1:
                        continue
                if a < i or b > j:
                    # Preserve real motion over arbitrarily long takes using a bounded crop.
                    obs = flag(x[i:j], m, key, rest)
                    if not obs:
                        continue
                    start, end, meta = max(obs, key=lambda q: q[1]-q[0])
                    a, b = i+start, i+end
                yield dict(key=key, segment=[i, j], core=[a, b], quality=meta)


def audit():
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    all_hits = []
    for row, record, x, low in records():
        for hit in choices(x, low, row, rest):
            all_hits.append(dict(**hit, index=record["index"], group=row["group"], actor=row["actor"],
                                 db=row["db"], subset=row["subset"]))
    print("TOTAL", len(all_hits), "GROUPS", len({r["group"] for r in all_hits}))
    for k in ("wave_l", "wave_r", "point_l", "point_r", "clap"):
        rows = [r for r in all_hits if r["key"] == k]
        print("PASS", k, len(rows), len({v["group"] for v in rows}), len({v["actor"] for v in rows}),
              Counter(r["subset"] for r in rows).most_common(8), flush=True)
    write(root()/"discovery.json", dict(rows=all_hits, code=sha256(Path(__file__)),
                                     audit=sha256(root()/"eligible/audit.json")))


if __name__ == "__main__":
    audit()
