"""Synchronized full-chain inspection in a fixed world frame, no re-smoothing or re-centring."""
import argparse
from collections import defaultdict
import math
from time import monotonic

import numpy as np

from round1.codec import check, decode201, sha256
from round3.metrics import posture, yaw, geodesic
from round3.protocol import load_json
from round7.projections import quant
from round7.video import limbs
from round8.projections import frame
from round9.video import motion
from .audit import verified, motion as stored
from .metrics import held
from .paths import ROLES, root, code, record
from .plan import load

STRIDE = 346
SCALE = 120.
# Newest first. Suffixes A and B denote separate training seeds, never different samples.
ORDER = (ROLES[2], ROLES[3], ROLES[0], ROLES[1])


def series(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["chain"]].append(r)
    for seq in groups.values():
        check([r["turn"] for r in seq] == list(range(1, len(seq)+1))
              and len({r["prefix"] for r in seq}) == 1, "wrong sequence")
    return dict(groups)


def assemble(out, responses, rows):
    pieces = []
    for r in rows:
        cid = r["case_id"]
        z = stored(out, cid, responses[cid])
        if not pieces:
            pieces.append(z["past"])
        else:
            check(np.max(np.abs(pieces[-1][-20:]-z["past"])) < 1.e-5, "replaced history")
        pieces.append(z["native"])
    x = np.concatenate(pieces)
    check(len(x) == 20+sum(r["n"] for r in rows), "duplicated overlap")
    return x, z["rest"]


def classify(j):
    low, high, feet, dh = posture(j)
    y = j[:, 0, 1]
    # Explanation only. Do not rescore a head bend as a pass.
    support = ((y >= .68) & (y < 1.16) & (dh >= .65) & (j[:, [4,5], 1].min(1)-y < -.26)
               & (feet >= -.115) & (feet <= .163))
    return np.where(high, 2, np.where(low, 1, np.where(support, 3, 0))).astype("u1")


def encode(x, rest, body):
    c = decode201(x, rest)
    joints, q = c["joints"].astype(float), c["pose_mats"].astype(float)
    # Orient once by the observed last pelvis frame (positive X is anatomical left).
    angle = math.radians(float(yaw(q)[19]))
    base = joints[19, 0]
    cams = [(math.cos(t), -math.sin(t), base[0], base[2], 0., SCALE)
            for t in (angle, angle-math.pi/2)]
    clip = motion(x, rest, body, None)
    packed = frame(clip, cams)
    w = np.r_[0., geodesic(q[1:, 16:18], q[:-1, 16:18]).max(1)*30.]
    speed = quant(w*10., "<u2").reshape(-1, 1).view("u1")
    phase = classify(joints)
    flags = ((clip[3][:, 0] < -.05).astype("u1") + 2*(clip[3][:, 1] < -.05).astype("u1")
             + 4*(w > 1000.).astype("u1"))
    data = np.concatenate((packed, speed, phase[:, None], flags[:, None]), 1)
    check(data.shape == (len(x), STRIDE) and data.dtype == np.uint8, "wrong frame record")
    return data, clip[3], w


def load_clip(path, item):
    check(sha256(path) == item["sha"], "projection checksum")
    return np.fromfile(path, dtype="u1").reshape(item["frames"], STRIDE)


def task(role, verify=False, pilot=False):
    out, evidence = verified(role)
    rows = load()["rows"]
    dest = root()/("examples" if pilot else "tracks")/role
    dest.mkdir(exist_ok=True, parents=True)
    sfile = root()/("scores_"+role+".json")
    scores = load_json(sfile)["rows"]
    parts = limbs()
    results, controls = {}, {}
    start = monotonic()
    for chain, group in series(rows).items():
        if pilot and not (chain.startswith(("U01_", "M01_", "C01_"))):
            continue
        x, rest = assemble(out, evidence["rows"], group)
        v, levels, w = encode(x, rest, parts)
        start_frame = 20
        for r in group:
            key = r["case_id"]
            end = start_frame+r["n"]
            a = scores[key]["native"]
            sub = v[start_frame:end, 344]
            # Cross join involves the same rotations, not the same redundant XYZ rounding.
            check(abs(w[start_frame]-a["shoulder"]["join"]) < .001 and
                  abs(w[start_frame+1:end].max()-a["shoulder"]["peak"]) < .001,
                  "rendered shoulder drift")
            controls[key] = dict(lower_support=held((sub == 2) | (sub == 3), sub == 1),
                                 feet_m=float(levels[start_frame:end, 1].min()),
                                 hands_m=float(levels[start_frame:end, 0].min()))
            start_frame = end
        f = dest/(chain+".bin")
        if not f.exists() and not verify:
            with f.open("xb") as fp:
                fp.write(v.tobytes())
        check(f.read_bytes() == v.tobytes(), "projection drift")
        results[chain] = dict(sha=sha256(f), frames=len(v))
        if len(results) % 68 == 0:
            print("PROJECTED", role, len(results), round(monotonic()-start, 2), flush=True)
    check(len(results) == (68 if pilot else 1088), "missing clips")
    doc = dict(role=role, index=results, cases=controls, response=sha256(out/"responses.json"),
               method=code("tracks"), scores=sha256(sfile))
    record(dest/"index.json", doc, verify)
    print("TRACKS_OK", role, sum(t["frames"] for t in results.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ROLES)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    task(a.role, a.verify, a.pilot)
