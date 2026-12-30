from common import *
from score_base import csvout
from paired import read


def seated():
    rows = []
    for f in ("cases.csv", "confirm_cases.csv"):
        for r in read(f):
            q = r["q"]
            if q not in ("FTR", "FTL"):
                continue
            side = int(q.endswith("R"))
            path = D / "raw" / (r["key"] + ".npy")
            buf = path.read_bytes()
            assert hashlib.sha256(buf).hexdigest() == r["artifact"]
            d = check(buf, q, int(r["frames"]), int(r["seed"]))
            x = d["motion"][0].transpose(2, 0, 1)
            w = x[:, 20 + side, 1]
            k = x[:, 4 + side, 1]
            y = (w - x[:, 16 + side, 1]) * 100
            rows.append(
                dict(
                    arm=r["arm"],
                    q=q,
                    cohort="confirm" if r["set"] == "confirm" else "main",
                    seed=r["seed"],
                    seconds=int(r["frames"]) // 30,
                    wrist_vs_knee_cm=round(float(w[-1] - k[-1]) * 100, 3),
                    wrist_vs_shoulder_cm=round(float(y[-1]), 3),
                    peak_to_last_cm=round(float(y.max() - y[-1]), 3),
                    tail_range_cm=round(float(np.ptp(y[-10:])), 3),
                    both=int(r["both"]),
                    wave=int(r["wave"]),
                )
            )
    assert len(rows) == 320
    csvout("seated.csv", rows)
    for group in ["main", "confirm"]:
        for q in ("FTR", "FTL"):
            for n in [3, 6]:
                items = [
                    x
                    for x in rows
                    if x["arm"] == "RT" and x["q"] == q and x["cohort"] == group and x["seconds"] == n
                ]
                print(
                    group,
                    q,
                    n,
                    [
                        round(float(np.median([x[k] for x in items])), 1)
                        for k in ("wrist_vs_shoulder_cm", "wrist_vs_knee_cm", "peak_to_last_cm")
                    ],
                )


if __name__ == "__main__":
    seated()
