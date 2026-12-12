"""Describe FK height errors at finer scales. This does not affect the promotion rule."""
import argparse

import numpy as np

from round1.codec import check, decode201


def describe(tracks):
    """Keep equal-case weights separate from pooling frames of unequal duration."""
    y = np.concatenate([r[0] for r in tracks])
    hip = np.concatenate([r[1] for r in tracks])
    low = y < 0
    high = y > .16
    phases = [hip <= .31, (hip > .31) & (hip < .68), hip >= .68]
    return dict(
        n=len(tracks), frames=len(y),
        negative_case_average=float(np.mean([(v < 0).mean() for v, _ in tracks])),
        negative_frames=float(low.mean()),
        negative_depth_mm=float(-1000*y[low].mean()) if low.any() else 0.,
        neg_1cm=float((y < -.01).mean()), neg_2cm=float((y < -.02).mean()),
        neg_5cm=float((y < -.05).mean()), neg_10cm=float((y < -.1).mean()),
        above_16cm=float(high.mean()), worst_mm=float(-y.min()*1000), highest_mm=float(y.max()*1000),
        phase_neg=[float(low[mask].mean()) if mask.any() else None for mask in phases],
        cases_min_5cm=sum(float(v.min()) < -.05 for v, _ in tracks),
        cases_negative=sum(float(v.min()) < 0 for v, _ in tracks),
        end_hip=np.percentile([np.median(u[-15:]) for _, u in tracks], [10, 50, 90]).tolist())


def run(modes, target):
    from round3.protocol import write
    from .baselines import datasets, OUT
    from .evidence import archives
    sets, past = datasets()
    result = {k: {} for k in modes}
    for tag in ("primary", "swap"):
        tracks = {k: [] for k in modes}
        for h, _, rr, movies in archives(tag, sets[tag], modes):
            for i, row in enumerate(rr):
                if row["condition"] != "rise":
                    continue
                for k in modes:
                    obs = past[row["prefix_id"]]
                    x = movies[k][i]
                    check(np.array_equal(x[:h], obs["hy"]), "modified prefix")
                    j = decode201(x, obs["rest_joints"])["joints"][h:].astype(float)
                    tracks[k].append((j[:, [7, 8, 10, 11], 1].min(1), j[:, 0, 1]))
        for k, entries in tracks.items():
            check(len(entries) == 200, "missing rise examples")
            result[k][tag] = describe(entries)
    write(OUT/target, result)
    print("FOOT_REPORT", target, list(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["pilot", "long"])
    group = parser.parse_args().group
    run(("base", "round3", "pilot") if group == "pilot" else ("extend", "repeat"),
        group+"_contact.json")
