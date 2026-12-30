"""Issue #13. Frozen #198 high-wrist test, plus descriptive checks."""

from common import *
import csv, collections
from round3.metrics import posture


def excursion(y, threshold=8):
    lo = hi = None
    sign = 0
    n = 0
    for t in y:
        lo = min(lo, t) if lo is not None else t
        hi = max(hi, t) if hi is not None else t
        if sign <= 0 and t - lo >= threshold:
            sign = 1
            hi = t
            n += 1
        elif sign >= 0 and hi - t >= threshold:
            sign = -1
            lo = t
            n += 1
    return n


def longest(mask):
    ids = np.where(mask)[0]
    return max(np.split(ids, np.where(np.diff(ids) > 1)[0] + 1), key=len)


def span(mask):
    return len(longest(mask))


def wrist(x, v, k, rot):
    n = len(x)
    w = x[:, 20 + k] - x[:, 16 + k]
    h = w[:, 1] * 100
    y = np.convolve(np.pad((w * v).sum(1) * 100, 2, mode="edge"), np.ones(5) / 5, "valid")
    ix = longest(h >= -15)
    mid = y[ix]
    u = x[:, 16 + k] - x[:, 18 + k]
    t = x[:, 20 + k] - x[:, 18 + k]
    angle = np.degrees(
        np.arccos(
            np.clip((u * t).sum(1) / np.linalg.norm(u, axis=1) / np.linalg.norm(t, axis=1), -1, 1)
        )
    )
    # shoulder axis in the horizontal plane; perpendicular depth ignores heading sign
    depth = 100 * np.abs(v[:, 0] * w[:, 2] - v[:, 2] * w[:, 0])
    lateral = (np.abs(y) >= 40) & (depth < 25) & (angle >= 145) & (h >= -15)
    last = longest((h >= -15) & (np.arange(n) >= 2 * n // 3))
    end = bool(h[-1] <= -35)
    legs = excursion(mid)
    peak = float(h.max())
    ww = float(np.ptp(mid)) if len(ix) else 0
    # Geodesic angle at wrist relative to first high sample, also include rotation changes.
    r = rot[:, 20 + k].astype(float)
    gd = lambda a, b: np.degrees(np.arccos(np.clip(((a * b).sum(axis=(-1, -2)) - 1) / 2, -1, 1)))
    rot_arc = float(gd(r[ix[1:]], r[ix[:-1]]).sum()) if len(ix) > 1 else 0
    return dict(
        legs=legs,
        legs6=excursion(mid, 6),
        legs10=excursion(mid, 10),
        wave=int(legs >= 3),
        lower=int(end),
        both=int(legs >= 3 and end),
        end_cm=round(h[-1], 3),
        peak_cm=round(peak, 3),
        width_cm=round(ww, 3),
        high_frames=len(ix),
        onset=int(ix[0]) if len(ix) else -1,
        last_high=int(ix[-1]) if len(ix) else -1,
        last10_low=int(np.all(h[-10:] <= -35)),
        late_legs=excursion(y[last]),
        sustain=int(legs >= 3 and excursion(y[last]) >= 2),
        lateral_straight_frames=span(lateral),
        side_hold=int(span(lateral) >= 15),
        elbow_deg=round(float(np.median(angle[ix])), 2) if len(ix) else "",
        wrist_arc_deg=round(rot_arc, 2),
        end_last10_cm=round(float(np.median(h[-10:])), 2),
    )


def assess(d, q, n):
    x = d["motion"][0].transpose(2, 0, 1).astype(float)
    r = d["local_rot_mats"][0]
    assert (
        r.shape == (n, 22, 3, 3)
        and np.isfinite(r).all()
        and np.max(abs(r @ r.transpose(0, 1, 3, 2) - np.eye(3))) < 0.001
    )
    v = x[:, 17] - x[:, 16]
    v[:, 1] = 0
    v /= np.linalg.norm(v, axis=1)[:, None]
    side = int("right" in prompts[q])
    a = wrist(x, v, side, r)
    b = wrist(x, v, 1 - side, r)
    low, high, feet, _ = posture(x)
    state = low if q.startswith("F") else high
    return dict(
        side="R" if side else "L",
        **a,
        opp_legs=b["legs"],
        opp_peak_cm=b["peak_cm"],
        opp_wave=b["wave"],
        wrong_only=int(b["wave"] and not a["wave"]),
        both_wave=int(a["wave"] and b["wave"]),
        pose_frac=round(float(state.mean()), 4),
        pose_all=int(state.all()),
        foot_min_cm=round(float(feet.min()) * 100, 2),
        pelvis_dy_cm=round(float(np.ptp(x[:, 0, 1])) * 100, 2),
    )


def csvout(f, rows):
    with open(D / f, "w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


telekeys = "max_sim weighted_sim trust parts_R parts_L w_R w_L dc_R dc_L dc_removed_rms_R dc_removed_rms_L dc_pre_rms_R dc_pre_rms_L effective state intent horizon".split()


def record(arm, q, n, seed, raw="raw", teledir="tele"):
    key = name(arm, q, n, seed)
    f = D / raw / (key + ".npy")
    buf = f.read_bytes()
    d = check(buf, q, n, seed)
    m = d["segment_meta"][0]
    sha = hashlib.sha256(buf).hexdigest()
    assert m["model_forward_calls"] == 16
    t = {}
    if arm != "A":
        t = json.loads((D / teledir / (key + ".json")).read_text())
        assert (
            t["sha256"] == sha
            and t["case"] == key
            and t["seed"] == seed
            and t["text"] == prompts[q]
            and t["n"] == n
            and t["arm"] == arm
        )
        assert t["evidence"] == "round8.field" and t["flow"] == "round10.context"
        assert (
            abs(t["w_R"] - 0.97 * t["strength"] * t["trust"] * t["parts_R"]) < 1.0e-5
            and abs(t["w_L"] - 0.97 * t["strength"] * t["trust"] * t["parts_L"]) < 1.0e-5
        )
        assert n == 90 or t["dc_L"] == t["dc_R"] == 0
    row = dict(
        case=key,
        arm=arm,
        q=q,
        seed=seed,
        split="original" if seed in old else "new",
        frames=n,
        prompt=prompts[q],
        prefix=t.get("prefix", "none"),
        strength=t.get("strength", ""),
        **assess(d, q, n),
        **{k: t.get(k, "") for k in telekeys},
    )
    for k in ["top3", "raw3"]:
        for j in range(3):
            for prop in ["id", "text", "cos", "weight", "coverage"]:
                row[f"{k}_{j+1}_{prop}"] = t[k][j][prop] if t else ""
    row.update(
        inference_s=m.get("inference_s", m.get("aits_model_s", "")),
        generate_decode_s=m.get("generate_decode_s", ""),
        seam_max_m=m.get("seam_max_m", ""),
        mesh_min_m=m.get("future_mesh_min_m", ""),
        sha256=sha,
    )
    return row


def summarize(rows):
    groups = {}
    for r in rows:
        for tag in ("all", r["split"]):
            key = (r["q"], r["frames"], r["arm"], tag)
            groups.setdefault(key, []).append(r)
    out = []
    for (q, n, arm, tag), rr in groups.items():
        t = dict(q=q, frames=n, arm=arm, split=tag, total=len(rr))
        for k in [
            "wave",
            "lower",
            "both",
            "sustain",
            "side_hold",
            "wrong_only",
            "opp_wave",
            "pose_all",
            "last10_low",
        ]:
            t[k] = sum(r[k] for r in rr)
        for k in ["legs6", "legs10"]:
            t[k + "_wave"] = sum(r[k] >= 3 for r in rr)
        for k in [
            "width_cm",
            "high_frames",
            "peak_cm",
            "end_cm",
            "legs",
            "wrist_arc_deg",
            "late_legs",
            "pose_frac",
        ]:
            t[k + "_median"] = round(float(np.median([r[k] for r in rr])), 3)
        out.append(t)
    return out


def aggregate(partial=False):
    rows = []
    eq = []
    for n in [90, 180]:
        for q in prompts:
            for arm in arms:
                for seed in seeds:
                    key = name(arm, q, n, seed)
                    if partial and not (D / "raw" / (key + ".npy")).is_file():
                        continue
                    row = record(arm, q, n, seed)
                    rows.append(row)
                    if (
                        arm in ["A", "C"]
                        and q.startswith("P")
                        and n == 90
                        and seed in old
                        and os.environ.get("OLD")
                    ):
                        prev = "Lite" if arm == "A" else "R13"
                        f = Path(os.environ["OLD"]) / f"{prev}_{q[1]}_{seed}.npy"
                        y = check(f.read_bytes(), q, n, seed)
                        ref = assess(y, q, n)
                        x = np.load(D / "raw" / (key + ".npy"), allow_pickle=True).item()["motion"]
                        eq.append(
                            dict(
                                case=key,
                                max_err_mm=float(
                                    np.linalg.norm(x - y["motion"], axis=2).max() * 1000
                                ),
                                same_wave=int(ref["wave"] == row["wave"]),
                                same_lower=int(ref["lower"] == row["lower"]),
                            )
                        )
    assert partial or len(rows) == len(arms) * len(prompts) * 2 * len(seeds)
    return rows, eq


if __name__ == "__main__":
    partial = "--partial" in sys.argv
    rows, eq = aggregate(partial)
    summary = summarize(rows)
    for group in ("A", "C"):
        r = [y for y in eq if y["case"].startswith(group)]
        if r:
            print(
                group,
                len(r),
                max(y["max_err_mm"] for y in r),
                sum(y["same_wave"] for y in r),
                sum(y["same_lower"] for y in r),
            )
    if not partial:
        csvout("cases.csv", rows)
        csvout("group.csv", summary)
        if eq:
            csvout("reproduced.csv", eq)
        csvout(
            "evidence.csv",
            [
                {
                    k: v
                    for k, v in r.items()
                    if k in ["arm", "q", "prompt", "frames", "prefix"] + telekeys
                    or k.startswith(("top3_", "raw3_"))
                }
                for r in rows
                if r["seed"] == old[0] and r["arm"] != "A"
            ],
        )
    for r in summary:
        if r["split"] == "all" and r["q"] in ("P4", "P5", "L4", "L5", "SR", "FSR"):
            print(
                *(
                    r[k]
                    for k in [
                        "q",
                        "frames",
                        "arm",
                        "total",
                        "wave",
                        "lower",
                        "both",
                        "side_hold",
                        "sustain",
                        "width_cm_median",
                    ]
                )
            )
    print("TOTAL", len(rows))
