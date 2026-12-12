"""Explain the existing unilateral wave metric. This does not affect promotion."""
from collections import Counter
import argparse
import numpy as np
from scipy.signal import find_peaks

from round1.codec import check, decode201
from round3.metrics import expression, runs, smooth, range90, geodesic


def classify(j, q, right):
    """First failed condition, taking the best contiguous lifted interval."""
    idx = int(right)
    chest = q[:, 0] @ q[:, 3] @ q[:, 6] @ q[:, 9]
    p = smooth((j-j[:, 9:10]) @ chest)
    arm = p[:, 20+idx]-p[:, 16+idx]
    lift = (arm[:, 1] > -.075) & (p[:, 20+idx, 1]-p[:, 18+idx, 1] > .045)
    candidates = [(0, 0, 0., [0, 0], -1)]
    for a, b in runs(lift):
        lateral = arm[a:b, 0]
        peaks = [len(find_peaks(u, distance=5, prominence=.045)[0]) for u in (lateral, -lateral)]
        spread = float(range90(lateral))
        phase = 1 + int(b-a >= 15) + int(b-a >= 15 and spread >= .105)
        phase += int(phase == 3 and min(peaks) > 0)
        candidates.append((phase, b-a, spread, peaks, a))
    phase, length, spread, peaks, start = max(candidates)
    hit = expression(j, q, "wave_r" if right else "wave_l")
    check(hit == (phase == 4), "off-policy wave result")
    wrist = q[:, 20+idx]
    vs_first = geodesic(wrist, wrist[:1])
    return dict(hit=bool(hit), held_frames=int(length), start=int(start), range_cm=spread*100,
                peak_counts=peaks, wrist_local_p95_deg=float(np.percentile(vs_first, 95)),
                reason=("not_lifted", "brief", "width", "reversal", "hit")[phase])


def audit(modes, file):
    from round3.protocol import write, load_json
    from .baselines import datasets, OUT
    from .evidence import archives
    sets, past = datasets()
    pilot = modes[0] == "base"
    where = OUT/"evaluation"/("pilot" if pilot else "all")
    scores = load_json(where/"scores.json")
    result = {}
    halves = {k: {} for k in modes}
    for tag, items in sets.items():
        result[tag] = {}
        for h, _, rows, motions in archives(tag, items, modes):
            for i, r in enumerate(rows):
                if r["condition"] != "express":
                    continue
                wave = r["action"] in ("wave_r", "wave_l")
                late = (tag != "explicit" and r["future_frames"] == 180
                        and (wave or r["action"] in ("nod", "shake", "clap")))
                if not (wave or late):
                    continue
                obs = past[r["prefix_id"]]
                right = r["action"] == "wave_r"
                for name in modes:
                    x = motions[name][i]
                    check(np.array_equal(x[:h], obs["hy"]), "modified prefix")
                    c = decode201(x, obs["rest_joints"])
                    j, q = c["joints"][h:].astype(float), c["pose_mats"][h:].astype(float)
                    if late:
                        # Exploratory only. Some requests specify just a single gesture.
                        start, end = [expression(j[t:t+90], q[t:t+90], r["action"]) for t in (0, 90)]
                        passed = scores[name][tag][r["case_id"]]["continuous_success"]
                        halves[name][r["case_id"]] = dict(action=r["action"], first=start, last=end,
                                                          continuous=passed, both=start and end and passed)
                    if not wave:
                        continue
                    a = classify(j, q, right)
                    b = classify(j, q, not right)
                    result[tag].setdefault(name, {})[r["case_id"]] = dict(
                        action=r["action"], n=len(j), wanted=a, opposite=b)
        for name in modes:
            for action in ("wave_r", "wave_l"):
                rows = [v for v in result[tag][name].values() if v["action"] == action]
                check(len(rows) == 20, "unilateral diagnostic denominator")
                print(tag, name, action, Counter(v["wanted"]["reason"] for v in rows),
                      "other hits", sum(v["opposite"]["hit"] for v in rows), flush=True)
    for name, entries in halves.items():
        check(len(entries) == 100, "cross-duration expression subset")
        print(name, "both halves", sum(int(v["both"]) for v in entries.values()),
              Counter(v["action"] for v in entries.values() if v["both"]), flush=True)
    result["halves"] = halves
    write(OUT/file, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=["pilot", "long"])
    target = p.parse_args().group
    audit(("base", "round3", "pilot") if target == "pilot" else ("extend", "repeat"),
          target+"_wave_metrics.json")
