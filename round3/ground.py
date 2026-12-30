"""Split the ground-height warning into low and high excursions. No pose correction."""
from collections import defaultdict
import numpy as np

from round1.codec import check, decode201, decode272, sha256
from .secondary import write


def foot_ranges(joints):
    """Same 4-point proxy and tolerances as metrics.measure, not a force/contact sensor."""
    foot = joints[:, [7, 8, 10, 11], 1].min(axis=1)
    check(len(foot) > 0 and np.isfinite(foot).all(), "invalid foot geometry")
    return [float((foot < -.10).mean()), float((foot > .16).mean()),
            float(foot.min()), float(foot.max())]


def summarize(observations):
    samples = np.asarray(observations, dtype=float)
    check(samples.ndim == 2 and samples.shape[1] == 4 and len(samples), "missing geometry")
    return dict(n=len(samples), below=float(samples[:, 0].mean()), above=float(samples[:, 1].mean()),
                warning_gt_10pct=int(np.sum(samples[:, :2].sum(1) > .10+1.e-8)),
                min_cm=float(samples[:, 2].min()*100), max_cm=float(samples[:, 3].max()*100))


def run():
    from .protocol import ROOT, bins, load_json, plan
    rows, past = plan()
    scores = load_json(ROOT/"scores.json")
    result = {}
    for arm in ("hy", "v2"):
        folder = ROOT/"predictions"/arm
        ledger = load_json(folder/"complete.json")
        check(ledger["manifest"] == sha256(ROOT/"frozen_eval/protocol.json"), "wrong experiment")
        groups = defaultdict(lambda: defaultdict(list))
        for i, (h, n, rr) in enumerate(bins(rows, ledger["batch"])):
            if not h:
                continue
            source = folder/f"pack_{i:03d}.npz"
            check(sha256(source) == ledger["files"][source.name], "changed archive")
            with np.load(source, allow_pickle=False) as z:
                check(z["ids"].tolist() == [r["case_id"] for r in rr], "wrong order")
                for tag, suffix in (("base", "base"), ("adapt", "2k")):
                    m = arm+"_"+suffix
                    for x, r in zip(z[tag], rr):
                        hist = past[r["prefix_id"]]
                        check(len(x) == n+h and np.array_equal(x[:h], hist[arm]), "history mismatch")
                        rest = hist["rest_joints"]
                        motion = decode201(x, rest) if arm == "hy" else decode272(x, rest, hist)
                        item = scores[m][r["case_id"]]
                        obs = foot_ranges(motion["joints"][h:])
                        check(abs(item["bad_ground"]-obs[0]-obs[1]) < 1.e-6, "ground score mismatch")
                        groups[m][r["condition"]].append(obs)
                        if item["continuous_success"]:
                            groups[m][r["condition"]+"_passed"].append(obs)
        for m, classes in groups.items():
            check(all(len(classes[k]) == 200 for k in ("express", "hold", "rise")), "row count")
            result[m] = {k: summarize(v) for k, v in classes.items()}
    check(len(result) == 4, "missing model")
    write(ROOT/"ground_summary.json", result)
    print("GROUND_OK", len(result))


if __name__ == "__main__":
    run()
