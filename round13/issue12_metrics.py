"""Diagnostics on the actual NPY, no retiming, realignment or sample replacement."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

from round1.codec import check, decode201, read_npz, sha256
from round3.metrics import geodesic, yaw, wrap
from round6.plane import rot
from round7.sole import Sole, template
from round11.onset import metrics
from round13.attitude import measure


def sustained(x, n=3):
    return float(np.lib.stride_tricks.sliding_window_view(x, n).min(axis=-1).max())


def values(z, meta, sole):
    x = np.concatenate((z["past"], z["native"]))
    decoded = decode201(x, z["rest"])
    q = decoded["pose_mats"].astype(float)
    j = decoded["joints"].astype(float)
    check(np.max(np.abs(j[20:]-z["joints"])) < .0001, "different exported skeleton")
    t = torch.tensor(x[None], dtype=torch.float32)
    # NPY uses the display rest pelvis. Sole expects the study translation.
    y = t[..., 1]+float(z["rest"][0, 1])-sole.rest[0, 1]
    foot = sole.measure(rot(t), y)[0][0, 20:].numpy()
    check(foot.min() >= meta["future_mesh_min_m"]-2.e-5, "foot below body minimum")
    dist = np.linalg.norm(j[20]-j[19], axis=-1)
    vel = float(geodesic(q[20:23], q[19:22]).max()*30)
    arm = metrics(q[18:], j[18:])
    check(abs(dist.max()-meta["seam_max_m"]) < 2e-5, "wrong seam")
    angle = yaw(q[19:])
    forward = j[20:, 7:9]-j[20:, :1]-(j[19, 7:9]-j[19, :1])
    reach = np.linalg.norm(forward[..., [0, 2]], axis=-1)
    ground = foot.min(-1)
    hip = j[20:, 0, 1]-j[19, 0, 1]
    out = dict(seam=bool(vel <= 720 and dist.max() <= .16 and dist[0] <= .085),
               joint_cm=100*dist.max(), root_cm=100*dist[0], seam_dps=vel,
               shoulder_dps=max(arm["peak"], arm["join"]), body_min_cm=100*meta["future_mesh_min_m"],
               jump_cm=100*sustained(ground, 2), contact_end_cm=100*np.median(ground[-10:]),
               drop_cm=100*sustained(-hip), end_hip_cm=100*np.median(hip[-10:]),
               travel_cm=100*np.linalg.norm((j[20:, 0]-j[19, 0])[:, [0, 2]], axis=-1).max(),
               yaw_deg=float(abs(wrap(angle-angle[0])).max()),
               lean_deg=abs(measure(z["native"], z["rest"])[:, 0]).max(),
               foot_drift_cm=100*np.linalg.norm((j[20:, 7:9]-j[19, 7:9])[..., [0, 2]], axis=-1).max())
    for i, side in enumerate(("left", "right")):
        out[side+"_cm"] = 100*sustained(foot[:, i])
        out[side+"_knee_cm"] = 100*sustained(j[20:, i+4, 1]-j[19, i+4, 1])
        out[side+"_reach_cm"] = 100*sustained(reach[:, i])
    out["safe"] = bool(out["seam"] and out["shoulder_dps"] <= 1000 and out["body_min_cm"] >= -5)
    return out


def evidence(key, d):
    # Diagnostic proxies only. Direction, style, intent and timing still need human review.
    left, right = d["left_cm"], d["right_cm"]
    if key.startswith(("leg_", "knee_")):
        side = "left" if key.endswith("_l") else "right"
        target, other = (left, right) if side == "left" else (right, left)
        return target >= 8 and target > other and (key.startswith("leg_") or d[side+"_knee_cm"] >= 10)
    if key == "jump":
        return d["jump_cm"] >= 3 and abs(d["contact_end_cm"]) <= 3
    if key == "kick":
        return right >= 8 and right > left and d["right_reach_cm"] >= 25
    if key == "squat":
        return d["drop_cm"] >= 24 and abs(d["end_hip_cm"]) <= 12
    if key == "march":
        return min(left, right) >= 3
    if key == "lunge":
        return d["drop_cm"] >= 12 and d["left_reach_cm"] >= 20
    if key == "balance":
        return right >= 8 and left <= 5
    if key == "walk":
        return d["travel_cm"] >= 50
    if key == "turn":
        return d["yaw_deg"] >= 120
    return None


def assess(path, group="special"):
    here = path/group if (path/group).exists() else path
    book = json.loads((here/"responses.json").read_text())["rows"]
    sole = Sole(template()).eval()
    records = []
    for row in json.loads((path/"design.json").read_text()):
        name = row["case_id"]
        if name not in book:
            continue
        m = book[name]
        f = here/"motions"/(name+".npz")
        check(sha256(f) == m["sha"], "changed motion")
        v = values(read_npz(f), m["meta"], sole)
        r = dict(row, **v, direction=m["route"]["direction"], input=m["input"], output=m["output"],
                 proxy=evidence(row["action"], v), ms=m["ms_with_unpack"])
        records.append(r)
    check(len(records) == len(book) == (72 if group == "stress" else 64), "missing requests")
    return records


if __name__ == "__main__":
    for source in sys.argv[1:]:
        rows = assess(Path(source))
        target = Path(source)/"diagnostics.json"
        target.write_text(json.dumps(rows, indent=2, allow_nan=False, default=lambda a: a.item())+"\n")
        print(source)
        for key in dict.fromkeys(r["action"] for r in rows):
            group = [r for r in rows if r["action"] == key]
            print(key, sum(bool(r["proxy"]) for r in group), sum(r["safe"] for r in group),
                  "".join(str(r["direction"]) for r in group),
                  *(round(float(np.median([r[k] for r in group])), 1)
                    for k in ("left_cm", "right_cm", "jump_cm", "drop_cm", "travel_cm", "yaw_deg")))
        for r in rows:
            if not r["safe"]:
                print("RISK", r["case_id"], *[round(r[k], 1)
                      for k in ("body_min_cm", "shoulder_dps", "seam_dps", "joint_cm", "root_cm")])
