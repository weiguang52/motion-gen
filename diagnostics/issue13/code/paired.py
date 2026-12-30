import csv, itertools, math, json, numpy as np
from common import D, prompts, arms, seeds, new, old


def loadrows(f):
    with open(D / f, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def count(rr, key):
    return sum(int(r[key]) for r in rr)


def exact(w, l):
    n = w + l
    return round(min(1.0, 2.0 * sum(math.comb(n, k) for k in range(min(w, l) + 1)) / (2**n)), 6)


def pairs():
    data = loadrows("cases.csv")
    lookup = {(r["q"], r["frames"], r["arm"], r["seed"]): r for r in data}
    assert len(lookup) == len(data) == 2000
    group = loadrows("group.csv")
    assert len(group) == 600
    from score import csvout

    summary = []
    for q, n, other in itertools.product(prompts, ("90", "180"), ("A", "B", "D30", "D50")):
        for keys in ("wave", "lower", "both", "side_hold", "sustain"):
            for tag, ids in [("all", seeds), ("original", old), ("new", new)]:
                x, y = [
                    np.array([int(lookup[q, n, a, str(i)][keys]) for i in ids])
                    for a in ("C", other)
                ]
                w, l = int(sum(y > x)), int(sum(y < x))
                summary.append(
                    dict(
                        q=q,
                        n=n,
                        split=tag,
                        metric=keys,
                        control="C",
                        alternative=other,
                        total=len(ids),
                        C=sum(x),
                        alt=sum(y),
                        wins=w,
                        losses=l,
                        tied=len(x) - w - l,
                        delta_pp=round(100 * float((y - x).mean()), 2),
                        paired_exact_p_exploratory=exact(w, l),
                    )
                )
    csvout("paired.csv", summary)
    for d in group:
        if d["q"] in ("P4", "P5", "L4", "L5") and d["split"] == "new" and d["arm"] in arms:
            print(d["q"], d["frames"], d["arm"], d["wave"], d["lower"], d["both"])
    for a in arms:
        rr = [r for r in data if r["arm"] == a]
        print(
            a,
            "offside,other,pose",
            count(rr, "wrong_only"),
            count(rr, "opp_wave"),
            count(rr, "pose_all"),
        )
    for a in arms:
        for n in ("90", "180"):
            rr = [
                r
                for r in data
                if r["arm"] == a and r["frames"] == n and r["q"] in ("P4", "P5", "L4", "L5")
            ]
            print(
                a,
                n,
                "main 40, combined at 6/8/10",
                *[
                    sum(int(r[key]) >= 3 and int(r["lower"]) for r in rr)
                    for key in ("legs6", "legs", "legs10")
                ]
            )


if __name__ == "__main__":
    pairs()
