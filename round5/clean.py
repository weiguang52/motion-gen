"""Quarantine the ten pre-identified conflicts, without rewriting any source clip."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from round1.codec import check, decode201, sha256, read_npz
from round3.metrics import geodesic, norm, posture, runs
from round4.support_audit import discrepancy


PRIOR = ("1d4f1f8d23f7e693972086e0942c0d42e19120884f06045326f14d32bca56568",
         "5e58d10e728353dcaf91ec2db32d43d9158866a27e9d0d282d6339e252915e49")


def project():
    return Path(os.environ["Z"])


def digest(rows):
    content = json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def support_phases(j):
    """FK contact *proxy* for diagnostics. No force plates or annotations available."""
    foot = j[:, [7, 10, 8, 11]].reshape(-1, 2, 2, 3)
    near = foot[..., 1] < .08
    velocity = norm(np.diff(foot, axis=0, prepend=foot[:1]))*30
    quiet = (near & (velocity < .25)).any(-1)
    # Require stable evidence over at least five frames, ignore one-frame chatter.
    for a in range(2):
        for i, k in runs(~quiet[:, a]):
            if i and k < len(j) and k-i <= 2:
                quiet[i:k, a] = True
        for i, k in runs(quiet[:, a]):
            if k-i < 5:
                quiet[i:k, a] = False
    code = quiet @ np.array([1, 2])
    marks = np.r_[0, np.flatnonzero(np.diff(code))+1, len(j)]
    return [[int(a), int(b), ("-", "L", "R", "LR")[code[a]]] for a, b in zip(marks, marks[1:])]


def anatomy(c, h):
    joints, rotations = c["joints"], c["pose_mats"]
    j = joints[h-1:].astype(float)
    hip = j[:, 0, 1]
    thigh, shin = j[:, 4:6]-j[:, 1:3], j[:, 7:9]-j[:, 4:6]
    angles = np.degrees(np.arccos(np.clip((thigh*shin).sum(-1)/(norm(thigh)*norm(shin)), -1, 1)))
    low, high, _, _ = posture(j)
    phases = support_phases(j)
    knee = rotations[h-1:, 4:6]
    return dict(hip_y_m=[hip.min(), hip.max()], hip_range_m=float(np.ptp(hip)),
                knee_flexion_degrees=[angles.min(0).tolist(), angles.max(0).tolist()],
                knee_excursion=float(np.ptp(angles, axis=0).max()),
                peak_knee_increment=float(geodesic(knee[1:], knee[:-1]).max()),
                max_foot_shift=float(norm(j[:, [7, 8, 10, 11]]-j[:1, [7, 8, 10, 11]]).max()),
                start_frame=h-1, foot_proxy_intervals=phases, changes=len(phases)-1,
                low_fraction=float(low.mean()), standing_frames=int(high.sum()))


def scan(rows):
    from round3.protocol import PACK, load_json
    from round4.baselines import OUT
    prior = []
    for mode, expected in zip(("extend", "repeat"), PRIOR):
        path = OUT/(mode+"_support.json")
        check(sha256(path) == expected, "changed Round 4 audit")
        prior.append(load_json(path)["by_record"])
    check(prior[0] == prior[1] and len(prior[0]) == 39, "unequal source audits")
    stats = Path(os.environ["HYROOT"])/"stats"/"Std.npy"
    scale = np.load(stats, allow_pickle=False).reshape(-1)
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    order = sorted(prior[0], key=lambda k: (-prior[0][k]["discrepancy"], k))
    items = {}
    for r in rows:
        if r["pool"] != "low":
            continue
        key, h = r["id"], r["prefix"]
        x = read_npz(PACK/"features"/(key+".npz"))["hy"]
        score = discrepancy(x, h, scale)
        check(score == prior[0][key]["discrepancy"], "wrong source or normalization")
        items[key] = dict(id=key, action=r["text"], sha256=r["sha256"], group=r["group"],
                          quarantine=key in order[:10], discrepancy=score,
                          **anatomy(decode201(x, rest), h))
    check(set(order) == set(items), "missing or duplicated replay")
    return [items[k] for k in order]


def filtered(rows, audit):
    held = {v["id"] for v in audit if v["quarantine"]}
    check(len(held) == 10 and len(audit) == 39 and
          {r["id"] for r in rows if r["pool"] == "low"} == {v["id"] for v in audit},
          "unexpected exclusion set")
    out = [r for r in rows if r["id"] not in held]
    check(len(out) == len(rows)-10 and not any(held.intersection(r["parents"]) for r in out),
          "excluded row or dependent window still in use")
    return out


def prepare():
    from round3.protocol import CB, PACK, DATA, write
    from round4.batch import load_data, DATA as PARENT
    from round4.baselines import OUT
    rows = load_data(DATA, CB/"frozen_v1", PACK, OUT/"data")
    audit = scan(rows)
    use = filtered(rows, audit)
    meta = dict(parent=PARENT, prior=PRIOR, before=len(rows), after=len(use), data=digest(use),
                quarantine=[v["id"] for v in audit if v["quarantine"]], records=audit)
    dest = project()/"replay.json"
    write(dest, meta)
    for v in audit[:10]:
        print(v["id"], *[round(v[k], 3) for k in (
              "discrepancy", "hip_range_m", "knee_excursion", "max_foot_shift", "changes", "low_fraction")])
    print("VERIFIED", len(use), digest(use))
    print("AUDIT", sha256(dest))


if __name__ == "__main__":
    prepare()
