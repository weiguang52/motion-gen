"""Offline skeleton viewer. Use raw coordinates for metrics; quantization affects display only."""

from common import *
import csv, base64, gzip


def get(file):
    with open(D / file, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pack(test=False):
    cases = get("cases.csv")
    extra = get("probe_cases.csv")
    assert len(cases) == 2000 and len(extra) == 520
    main = {}
    details = {}
    # Render each skeleton in its own frame-0 heading. Keep all later turns and root drift.
    for group, rows, path in [("main", cases, "raw"), ("extra", extra, "mechanism_raw")]:
        for r in rows:
            key = r["case"]
            q = r["q"]
            n = int(r["frames"])
            arm = r["arm"]
            seed = int(r["seed"])
            if test and (group != "main" or q not in ("P4", "P5")):
                continue
            f = D / path / (key + ".npy")
            buf = f.read_bytes()
            assert hashlib.sha256(buf).hexdigest() == r["sha256"]
            d = check(buf, q, n, seed)
            x = d["motion"][0].transpose(2, 0, 1).astype(float)
            axis = x[0, 16] - x[0, 17]
            axis[1] = 0
            axis /= np.linalg.norm(axis)
            base = x[0, 0].copy()
            base[1] = 0.0
            y = (x - base) @ np.stack(
                [axis, [0.0, 1.0, 0.0], np.cross(axis, [0.0, 1.0, 0.0])], axis=1
            )
            mm = np.rint(y * 500).astype(np.int16)
            step = np.diff(mm, axis=0, prepend=np.zeros_like(mm[:1]))
            # Channel-major deltas, 2 mm units
            blob = step.reshape(n, 66).T.copy().astype("<i2").tobytes()
            assert np.array_equal(
                np.frombuffer(blob, dtype="<i2").reshape(66, n).T.cumsum(axis=0), mm.reshape(n, 66)
            )
            if arm == "C" and n == 90 and seed == old[0]:
                details[q] = dict(
                    sim=float(r["max_sim"]),
                    weighted=float(r["weighted_sim"]),
                    trust=float(r["trust"]),
                    wr=float(r["w_R"]),
                    wl=float(r["w_L"]),
                    dcr=float(r["dc_R"]),
                    dcl=float(r["dc_L"]),
                    effective=r["effective"],
                    top=[[r[f"top3_{j}_text"], float(r[f"top3_{j}_weight"])] for j in (1, 2, 3)],
                )
            main[key] = [base64.b64encode(blob).decode("ascii")] + [
                float(r[a])
                for a in [
                    "legs",
                    "end_cm",
                    "width_cm",
                    "side_hold",
                    "opp_wave",
                    "late_legs",
                    "pose_frac",
                    "wave",
                    "lower",
                    "both",
                    "sustain",
                ]
            ]
    assert len(main) == (200 if test else 2520)
    payload = dict(
        x=main,
        seeds=seeds,
        details=details,
        prompts={k: v for k, v in prompts.items() if k in details},
        num=len(main),
    )
    b = gzip.compress(
        json.dumps(payload, separators=(",", ":")).encode("utf8"), compresslevel=6, mtime=0
    )
    return base64.b64encode(b).decode()


if __name__ == "__main__":
    for scope in ("focus", "all"):
        data = pack(scope == "focus")
        (D / (scope + ".b64")).write_text(data)
        print(scope, len(data))
