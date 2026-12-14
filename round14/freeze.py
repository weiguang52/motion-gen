"""Freeze the input-only shortlist, a one-time choice of world origin and a paired schedule."""
from collections import Counter

import numpy as np
import torch

from round1.codec import check, read_npz, sha256
from round3.protocol import load_json, write
from round5.clean import digest
from round5.rig import rebase
from round6.plane import rot
from round9.bridge import fingerprint
from round12.histories import rigs
from round12.plan import OOD, RISE, SERIES, SIT, prompt
from round13.body import Body
from .starts import BASE, LOCK, observe, pool, root

CHOSEN = ("G016", "G053", "G012", "G056")
PAD_CM = .04


def contact(hy, ref, show, body):
    """Highest of the front/rear near-ground minima over two feet and every frame (cm)."""
    h = torch.tensor(rebase(hy, ref, show)[0][None])
    level = body.world(rot(h))[0, ..., 1, :].flatten(-2)
    check(tuple(body.widths[:2]) == (1446, 1446), "foot template")
    surf = body.surface[:, :2892]
    y = (level@surf+h[0, :, 1:2]+body.rest[0, 1]).reshape(20, 2, -1)
    z = surf.reshape(22, 3, -1).sum(0)[2].reshape(2, -1)
    u = (z-z.amin(1, True))/(z.amax(1, True)-z.amin(1, True))
    patches = [y.masked_fill(mask, float("inf")).amin(2) for mask in (u > .35, u < .60)]
    return float(torch.stack(patches).amax()*100.)


def eligible(v):
    if not v:
        return False
    return (v["roll"] <= 2 and v["pitch"] <= 7 and v["hip_roll"] <= 2 and v["hip_pitch"] <= 8
            and v["shoulder"] <= 2 and v["com"] <= 3 and v["foot_drift"] <= .75
            and v["drop"] >= 48 and v["reach"] <= 18 and v["span"] <= .65
            and v["v"] <= 5 and v["wrist"] <= 4 and v["arm_drift"] <= 1.35
            and v["width"] >= 14 and v["max_width"] <= 38)


def align(hy, lo):
    # One constant for the entire input, before the first call. No output alignment.
    correction = PAD_CM-lo
    x = hy.copy()
    x[:, 1] += correction/100.
    check(abs(correction) < 3 and np.isfinite(x).all()
          and np.array_equal(x[:, 2:], hy[:, 2:]) and np.array_equal(x[:, 0], hy[:, 0])
          and np.max(abs(np.diff(x[:, 1])-np.diff(hy[:, 1]))) < 3.e-7, "changed pose or velocity")
    return x, correction


def design():
    rows = []
    for i in range(4):
        pid = f"N{i+1:02d}"

        def add(tag, index, j, phase, key, words, n, noise, form=0):
            chain = tag+pid[1:]+"_"+str(index)
            rows.append(dict(case_id=chain+"-"+str(j+1), chain=chain, turn=j+1, phase=phase,
                             action=key, text=words, n=n, seed=noise, form=form, prefix=pid))

        seed = 1450000+i*100
        for a, key in enumerate((("wave_r", "nod", "wave_l", "shake")[i],
                                  ("comb", "phones", "zip", "dental")[i])):
            alt = i%2 if key in OOD else 0
            add("U", a, 0, "single", key, prompt(key, alt), 90*(1+(i+a)%2), seed+a, alt)
        for a in range(2):
            for j, key in enumerate(SERIES[i+4*a]):
                alt = (i+j)%2 if key in OOD else 0
                add("M", a, j, "multi", key, prompt(key, alt), 90*(1+(j+i+a)%2), seed+10+3*a+j, alt)
        # Matched phrase and duration comparisons, same noise even across duration.
        key = ("wave_r", "nod", "point_l", "clap")[i]
        for f in ((0, 1), (2, 3), (0, 2), (1, 3))[i]:
            for d, n in enumerate((90, 180)):
                for j, (phase, action, words) in enumerate((("down", "sit", SIT[f]),
                          ("seated", key, prompt(key)), ("up", "rise", RISE))):
                    add("C", f*2+d, j, phase, action, words, n, seed+20+j, f)
    check(len({r["case_id"] for r in rows}) == len(rows) == 80, "broken design")
    return rows


def select():
    out = root()
    ref, show = rigs()
    body, count = Body(), Counter()
    candidates = {}
    for key, h, source in pool(out, ref, show, count):
        before = observe(h, ref, show, body)
        if before and before["lo"] >= 0 and before["hi"] <= 2.:
            count[key[0]+"_unaligned_feet"] += 1
        if eligible(before):
            count[key[0]+"_quiet"] += 1
            after, shift = align(h, before["lo"]) if abs(PAD_CM-before["lo"]) < 3 else (None, None)
            if after is None or contact(after, ref, show, body) > 1.05:
                continue
            info = observe(after, ref, show, body)
            check(eligible(info) and info["minimum"] >= 0 and info["hi"] <= .70, "floating start")
            candidates[key] = (after, dict(key=key, **source, before=before, after=info,
                               floor_cm=shift, patches_cm=contact(after, ref, show, body),
                               history=fingerprint(after)))
    print("INPUT", dict(count), "qualified", list(candidates))
    check(set(CHOSEN) <= candidates.keys(), "missing selected start")
    return count, candidates
