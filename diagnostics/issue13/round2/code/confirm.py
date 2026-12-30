"""Evaluate the ten additional seeds separately. No mixing across stages."""

from audit import *
from paired import read, intervals


def confirm():
    total = []
    summary = []
    for n in (90, 180):
        for q in extra:
            for a in arms:
                v = [dict(score_case(a, q, n, i), set="confirm") for i in holdout]
                total.extend(v)
                summary.append(sec(q, a, n, v))
    assert len(total) == 1120 and len(set(z["key"] for z in total)) == 1120
    csvout("confirm_cases.csv", total)
    csvout("confirm_by_prompt.csv", summary)
    for a in arms:
        y = [t for t in total if t["arm"] == a]
        print(a, len(y), *[sum(t[k] for t in y) for k in ["seam_fail", "deep", "shoulder_fail"]])
        print(
            "end",
            [sum(t["both"] for t in y if t["frames"] == n and t["group"] == "end") for n in [90, 180]],
        )


def evaluate_pair():
    # Compare the same random draw, including cases that originally failed.
    before = {r["key"]: r for r in read(Path(os.environ["PRIOR"]) / "cases.csv")}
    after = {r["key"]: r for r in read("cases.csv")}
    assert len(before) == 3840 and before.keys() == after.keys()
    diffs = []
    for k, a in after.items():
        b = before[k]
        assert [a[t] for t in ("prefix", "seed", "arm", "prompt", "release")] == [
            b[t] for t in ("prefix", "seed", "arm", "prompt", "release")
        ]
        same = b["motion_hash"] == a["motion_hash"]
        if not same:

            def loadout(d):
                buf = (d / "raw" / (k + ".npy")).read_bytes()
                return check(buf, a["q"], int(a["frames"]), int(a["seed"]))

            one = loadout(Path(os.environ["PRIOR"]))
            two = loadout(D)
            dist = 1000 * np.linalg.norm(one["motion"].astype(float) - two["motion"], axis=2).max(1)[0]
            angle = geodesic(one["local_rot_mats"][0], two["local_rot_mats"][0])
            # Allow for independent compiler and reduction noise.
            if float(dist.max()) < 0.1 and angle.max() < 0.1:
                continue
            assert a["release"] == "1", (k, dist.max(), angle.max())
            diff = np.flatnonzero(dist > 0.1)
            diffs.append(
                dict(
                    key=k,
                    arm=a["arm"],
                    q=a["q"],
                    seed=a["seed"],
                    frames=a["frames"],
                    max_shift_mm=round(float(dist.max()), 3),
                    first=int(diff[0]) if len(diff) else "",
                    last=int(diff[-1]) if len(diff) else "",
                    first_mm=round(float(dist[0]), 4),
                    end_mm=round(float(dist[-1]), 4),
                    old_speed=b["shoulder_deg_s"],
                    speed=a["shoulder_deg_s"],
                    old_goal=b["success"],
                    goal=a["success"],
                    old_both=b["both"],
                    both=a["both"],
                    old_bad=b["shoulder_fail"],
                    bad=a["shoulder_fail"],
                )
            )
    if diffs:
        csvout("transport.csv", diffs)
    print("transport difference", len(diffs))
    print(
        "shoulder events",
        [k for k in before if before[k]["shoulder_fail"] == "1"],
        [k for k in after if after[k]["shoulder_fail"] == "1"],
    )


if __name__ == "__main__":
    if "compare" in sys.argv:
        evaluate_pair()
    else:
        confirm()
