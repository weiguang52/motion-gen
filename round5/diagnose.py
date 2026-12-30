"""Local movement, timing and side diagnostics. Never used during generation."""
from collections import Counter, defaultdict

import numpy as np
from scipy.spatial.transform import Rotation

from round1.codec import check, decode201, sha256
from round3.metrics import (expression, range90, smooth, span, returned, norm)
from round4.hands import classify
from round4.windows import CYCLIC
from .clean import project


def inspect(x, h, rest, key):
    a = decode201(x, rest)
    j, q = [a[k][h:].astype(float) for k in ("joints", "pose_mats")]
    yes = expression(j, q, key)
    data = dict(raw=yes, reason="hit" if yes else "miss")
    chest = q[:, 0] @ q[:, 3] @ q[:, 6] @ q[:, 9]
    angle = np.degrees(Rotation.from_matrix(chest @ chest[0].T).magnitude())
    data["torso"] = float(np.percentile(angle, 95))
    if key.endswith(("_r", "_l")):
        other = expression(j, q, key[:-1]+("l" if key.endswith("r") else "r"))
        data.update(other=other, exact=yes and not other)
    if key in CYCLIC:
        mid = len(j)//2
        data["early"] = expression(j[:mid], q[:mid], key)
        data["late"] = expression(j[mid:], q[mid:], key)
        data["repeat"] = data["early"] and data["late"]
    if key.startswith("wave"):
        a = classify(j, q, key == "wave_r")
        data.update(width=a["range_cm"], lift=a["held_frames"], reason=a["reason"],
                    last_lift=a["start"]+a["held_frames"])
        if yes and data["other"]:
            data["reason"] = "both"
    if key in ("nod", "shake"):
        r = q[:, 12] @ q[:, 15]
        vals = smooth(np.degrees(Rotation.from_matrix(r @ r[0].T).as_rotvec()))
        i = int(key == "shake")
        y = vals[:, i]
        lo = 10. if i else 5.
        data.update(pitch=float(range90(vals[:, 0])), yaw=float(range90(vals[:, 1])))
        if not yes:
            data["reason"] = ("amplitude" if range90(y) < lo else
                              "no_return" if not returned(y, lo) else
                              "wrong_axis" if range90(y) < 1.1*range90(vals[:, 1-i]) else "bow")
    if key == "open":
        p = smooth((j-j[:, 9:10]) @ chest)
        arm = p[:, 20:22]-p[:, 16:18]
        width = (arm[:, :, 0]*[1., -1.]).min(1)
        height = arm[:, :, 1].min(1)
        both = (width > .275) & (height > -.225)
        data.update(width=float(width.max()*100), height=float(height.max()*100),
                    span=int(span(both)), travel=float(norm(range90(arm)).min()*100))
        if not yes:
            data["reason"] = ("travel" if data["travel"] <= 7.5 else "width" if max(width) <= .275
                              else "height" if max(height) <= -.225 else "coordination")
    return {k: v.item() if isinstance(v, np.generic) else v for k, v in data.items()}


def aggregate(values):
    fields = [k for k, v in values[0].items() if k != "reason"]
    data = {k: (sum(int(v[k]) for v in values) if isinstance(values[0][k], (bool, np.bool_))
                else round(float(np.median([v[k] for v in values])), 3)) for k in fields}
    return dict(n=len(values), reasons=dict(Counter(v["reason"] for v in values)), **data)


def training():
    from round3.protocol import PACK, load_json, write
    from round4.batch import DATA
    from round4.baselines import OUT
    check(sha256(OUT/"data/round4.json") == DATA, "window manifest changed")
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    by_id = {r["id"]: r["action"] for r in load_json(PACK/"round3.json")["records"]}
    table = defaultdict(list)
    for item in load_json(OUT/"data/round4.json")["records"]:
        if not item["accepted"] or item["pool"] != "implicit" or item["future"] not in (90, 180):
            continue
        p = OUT/"data/windows"/(item["id"]+".npy")
        check(sha256(p) == item["sha256"], "training file changed")
        act = by_id[item["source"]]
        table[act+str(item["future"])].append(inspect(np.load(p, allow_pickle=False), 20, rest, act))
    out = {k: aggregate(v) for k, v in sorted(table.items())}
    write(project()/"gesture_audit.json", out)
    for k, v in out.items():
        print(k, v["n"], v.get("exact", v["raw"]), v.get("repeat", "-"), v["reasons"])


if __name__ == "__main__":
    training()
