"""Frozen research cases and kinematic proxies, never imported by the sampler."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from round1.codec import check, sha256
from round3.metrics import norm, range90, span, smooth
from round3.protocol import load_json, write
from round4.baselines import datasets, PROTOCOL
from round5.clean import digest

# Novel relative to the six R5 oscillator labels, not claims about the HY pretrain.
TASKS = {
    "salute": "A person gives a salute with their right hand at the right temple.",
    "wipe": "A person wipes sweat from their forehead with their right hand.",
    "drink": "A person raises an imaginary cup to their mouth with their right hand and takes a sip.",
    "diagonal": "A person stretches their left arm up and points diagonally upward to the left.",
    "palms": "A person presses both palms together in front of their chest and holds them there.",
    "overhead": "A person raises both hands high above their head and holds them up.",
}
MOVE = {
    "rise": "A person rises from the floor to stand upright.",
    "wave_r": "A person waves their right hand from side to side.",
    "nod": "A person nods their head gently.",
    "clap": "A person claps their hands together.",
}
CHAINS = (("rise", "wave_r"), ("wave_r", "rise"), ("nod", "clap", "rise"))
SEEDS = (307, 911)


def extra_cases():
    cases, _ = datasets()
    per_group = defaultdict(set)
    for r in cases["primary"]:
        if r["prefix_id"]:
            per_group[r["group"]].add(r["prefix_id"])
    roots = [sorted(v)[2] for v in per_group.values()]
    check(len(roots) == 8 and all(len(v) == 5 for v in per_group.values()), "held identities")
    novel, turns = [], []
    for pid in sorted(roots):
        for seed in SEEDS:
            for n in (90, 180):
                for key, text in TASKS.items():
                    novel.append(dict(case_id=f"N{pid}-{key}-{n}-{seed}", prefix_id=pid,
                                      prompt=text, action=key, seed=seed, future_frames=n))
            for seq, actions in enumerate(CHAINS):
                for turn, act in enumerate(actions):
                    chain = f"C{pid}-{seq}-{seed}"
                    turns.append(dict(case_id=f"{chain}-{turn+1}", chain=chain, turn=turn+1,
                                 prefix_id=pid, future_frames=75, seed=seed+turn, prompt=MOVE[act],
                                 action=act, standing="rise" in actions[:turn]))
    check(len(novel) == 192 and len(turns) == 112, "bad extra roster")
    return {"novel": novel, "turns": turns}


def roster():
    data = extra_cases()
    return dict(protocol=PROTOCOL, code=sha256(Path(__file__)), rows=data, digest=digest(data))


def locked():
    p = Path(os.environ["T"])/"extensions.json"
    rows = load_json(p)
    check(rows == roster(), "changed additional tests")
    return rows["rows"]


def proximity(j, q, key):
    """Anatomical wrist evidence only. No inferred object, gaze or finger contacts."""
    basis = q[:, 0] @ q[:, 3] @ q[:, 6] @ q[:, 9]
    p = smooth((j-j[:, 9:10]) @ basis)
    hand = p[:, 20:22]
    head = p[:, 15]
    shoulder = p[:, 16:18]
    arm = hand - shoulder
    moved = norm(range90(arm))
    dist = norm(hand[:, 0]-hand[:, 1])
    right = hand[:, 1]-head
    if key == "salute":
        active = (right[:, 0] < -.025) & (norm(right) < .235) & (right[:, 1] > -.11)
        return bool(span(active) >= 7 and moved[1] >= .12)
    if key == "wipe":
        active = (norm(right) < .28) & (right[:, 1] > -.065) & (right[:, 2] > -.035)
        from round3.metrics import runs
        return bool(any(b-a >= 7 and range90(right[a:b, 0]) >= .075 for a,b in runs(active)))
    if key == "drink":
        near = norm(right - np.array([-.055, -.08, .16])) < .165
        return bool(span(near) >= 7 and moved[1] >= .13 and range90(right[:,1]) > .075)
    if key == "diagonal":
        v = arm[:,0]
        direct = (v[:,0] > .18) & (v[:,1] > .16) & (norm(v) > .39)
        return bool(span(direct) >= 9 and moved[0] >= .12)
    if key == "palms":
        front = (hand[:,:,2] > .07).all(1)
        level = ((arm[:,:,1] > -.28) & (arm[:,:,1] < .12)).all(1)
        return bool(span(front & level & (dist < .21)) >= 15 and moved.min() > .075)
    if key == "overhead":
        return bool(span((hand[:,:,1] > head[:,1:2] + .08).all(1)) >= 9 and moved.min() > .12)
    raise KeyError(key)


def cadence(j, q):
    """Measure cycles only between consecutive local wrist-distance minima.

    Do not convert initial approach from rest or final arm release into amplitude.
    Missing repetition is counted explicitly, including one-off claps.
    """
    basis = q[:,0] @ q[:,3] @ q[:,6] @ q[:,9]
    p = (j-j[:,9:10]) @ basis
    dist = norm(p[:,20]-p[:,21])
    from scipy.ndimage import gaussian_filter1d
    d = gaussian_filter1d(dist, .85)
    near = find_peaks(-d, prominence=.04, distance=4)[0]
    contact = near[(d[near] < .24) & ((p[near,20:22,1]-p[near,16:18,1]).mean(1) > -.33)]
    widths, intervals = [], []
    for a, b in zip(contact, contact[1:]):
        widths.append(float(100*(d[a:b].max()-.5*(d[a]+d[b]))))
        intervals.append(float((b-a)/30.))
    return dict(closures=len(contact), intervals_s=intervals, excursion_cm=widths,
                closest_cm=float(dist.min()*100.), seconds=len(j)/30.)


if __name__ == "__main__":
    data = roster()
    path = Path(os.environ["T"])/"extensions.json"
    write(path, data)
    print("EXTRA_LOCK", sha256(path), data["digest"])
