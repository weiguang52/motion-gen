"""Explain concentration of failures without modifying the frozen scoring rules."""
from collections import Counter

import numpy as np
from scipy.signal import find_peaks

from round1.codec import check, decode201, sha256, JOINTS
from round3.metrics import expression, norm, smooth, geodesic
from round3.protocol import load_json, write
from round4.baselines import datasets
from .clean import project
from .evidence import archives, MODELS


def clap(j, q):
    """Recompute the existing two-wrist diagnostic in the local chest basis."""
    chest = q[:, 0] @ q[:, 3] @ q[:, 6] @ q[:, 9]
    p = smooth((j-j[:, 9:10]) @ chest)
    hands = p[:, 20:22]
    height = (hands-p[:, 16:18])[:, :, 1].mean(1)
    distance = norm(hands[:, 0]-hands[:, 1])
    valleys = find_peaks(-distance, prominence=.075, distance=5)[0]
    near = valleys[distance[valleys] < .205]
    valid = near[height[near] > -.31]
    check(bool(len(valid)) == expression(j, q, "clap"), "clap rule changed")
    reason = ("motion" if not len(valleys) else "distance" if not len(near)
              else "height" if not len(valid) else "hit")
    return dict(reason=reason, closest_cm=float(distance.min()*100),
                candidate_cm=float(distance[valleys].min()*100) if len(valleys) else None,
                events=len(valid))


def rise_reason(x):
    if x["continuous_success"]:
        return "hit"
    if not x["seam_ok"]:
        return "seam"
    if not x["success"]:
        return "endpoint"
    return "mid_height" if x["middle_frames"] < 4 else "vertical_step"


def rotation_peak(c, h, r, record):
    q = c["pose_mats"][h-1:].astype(np.float64)
    angles = geodesic(q[1:], q[:-1])*30
    frame, joint = np.unravel_index(angles.argmax(), angles.shape)
    value = float(angles[frame, joint])
    check(abs(record["angular_peak"]-value) < 1.e-5, "angular speed drift")
    return dict(deg_s=value, frame=int(frame), joint=JOINTS[joint], n=r["future_frames"],
                condition=r["condition"], passes=record["continuous_success"], action=r["action"])


def summarize_peaks(items):
    high = [x for x in items.values() if x["deg_s"] > 740.]
    out = dict(n=len(items), above_740=len(high), joints=dict(Counter(v["joint"] for v in high)),
               actions=dict(Counter(v["action"] for v in high)), passes=sum(v["passes"] for v in high),
               first_three=sum(v["frame"] < 3 for v in high),
               first_half=sum(v["frame"]*2 < v["n"] for v in high))
    for kind in ("express", "hold", "rise", "all"):
        part = [x["deg_s"] for x in items.values() if kind == "all" or x["condition"] == kind]
        out[kind] = dict(count=len(part), high=sum(x > 740. for x in part),
                         distribution=np.percentile(part, [50, 95, 100]).tolist())
    out["largest"] = sorted(items.items(), key=lambda p: -p[1]["deg_s"])[:5]
    return out


def run():
    sets, past = datasets()
    folder = project()/"evaluation/all"
    info = load_json(folder/"summary.json")
    check(sha256(folder/"scores.json") == info["scores_sha256"], "changed scores")
    results = load_json(folder/"scores.json")
    report = {}
    for tag in ("primary", "swap"):
        entries = {m: {} for m in MODELS}
        peaks = {m: {} for m in MODELS}
        for h, n, rows, raw in archives(tag, sets[tag], MODELS):
            for i, r in enumerate(rows):
                if not h or (tag == "swap" and r["action"] != "clap"):
                    continue
                for m in MODELS:
                    c = decode201(raw[m][i], past[r["prefix_id"]]["rest_joints"])
                    key = r["case_id"]
                    if tag == "primary":
                        peaks[m][key] = rotation_peak(c, h, r, results[m][tag][key])
                    if r["action"] != "clap":
                        continue
                    v = clap(c["joints"][h:].astype(float), c["pose_mats"][h:].astype(float))
                    check((v["reason"] == "hit") == results[m][tag][key]["action_ok"], "rule mismatch")
                    entries[m][key] = v
        report[tag] = {}
        for m, values in entries.items():
            actions = list(values.values())
            rises = [results[m][tag][r["case_id"]] for r in sets[tag] if r["condition"] == "rise"]
            check(len(rises) == 200 and len(actions) == 20, "wrong denominators")
            report[tag][m] = dict(clap=dict(Counter(r["reason"] for r in actions)),
                                  median_closest_cm=float(np.median([x["closest_cm"] for x in actions])),
                                  rise=dict(Counter(map(rise_reason, rises))), rows=values)
            if tag == "primary":
                p = summarize_peaks(peaks[m])
                check(p["n"] == 600 and abs(p["all"]["distribution"][1] -
                      info["metrics"][m]["p95"]["angular_peak"]) < 1.e-5, "peak mismatch")
                report[tag][m]["angles"] = p
            print(tag, m, report[tag][m]["clap"], report[tag][m]["rise"], flush=True)
    write(project()/"motion_checks.json", dict(report=report, scores_sha256=info["scores_sha256"]))


if __name__ == "__main__":
    run()
