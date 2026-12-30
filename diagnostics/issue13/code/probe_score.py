"""Break down side effects of the strength knob, with paired motion checks."""

from score import *
from itertools import product


def probe():
    rows = []
    ref = []
    for q, n, seed, mode in product(
        ["P4", "P5", "L4", "L5"],
        [90, 180],
        seeds,
        ("Ref", "V0", "Z", "Drop1", "Cos", "No18", "NoDC"),
    ):
        if n == 180 and mode == "NoDC":
            continue
        row = record(mode, q, n, seed, "mechanism_raw", "mechanism_tele")
        t = json.load(open(D / "mechanism_tele" / (row["case"] + ".json")))
        if mode == "Ref":
            ref.append(t["reference_error_mm"])
            assert ref[-1] < 0.1
        # save proper effects, not the native estimates for a deliberately disabled term
        if mode == "NoDC":
            for k in ("dc_R", "dc_L", "dc_removed_rms_R", "dc_removed_rms_L"):
                row[k] = 0.0
        if mode == "V0":
            row["w_R"] = row["w_L"] = 0.0
        keys = [
            "case",
            "arm",
            "q",
            "seed",
            "split",
            "frames",
            "side",
            "legs",
            "legs6",
            "legs10",
            "wave",
            "lower",
            "both",
            "sustain",
            "late_legs",
            "side_hold",
            "end_cm",
            "high_frames",
            "peak_cm",
            "width_cm",
            "wrong_only",
            "opp_wave",
            "pose_frac",
            "pose_all",
            "lateral_straight_frames",
            "elbow_deg",
            "seam_max_m",
            "w_R",
            "w_L",
            "dc_R",
            "dc_L",
            "sha256",
        ]
        row.update(
            reference_error_mm=t.get("reference_error_mm", ""),
            alternative_text=t.get("alternate_top", [""])[0],
        )
        rows.append(row)
    assert len(rows) == 520 and len(ref) == 80
    print("MECHANISM", len(rows), "ref", len(ref), "max_mm", max(ref))
    csvout(
        "probe_cases.csv",
        [{k: r[k] for k in keys + ["reference_error_mm", "alternative_text"]} for r in rows],
    )
    csvout("probe_group.csv", summarize(rows))
    for q in ("P4", "P5", "L4", "L5"):
        for n in (90, 180):
            s = [
                r
                for r in summarize(rows)
                if r["q"] == q and r["frames"] == n and r["split"] == "all"
            ]
            print(
                q,
                n,
                " ".join(
                    f"{r['arm']}:{r['wave']}/{r['lower']}/{r['both']}/{r['side_hold']}" for r in s
                ),
            )


if __name__ == "__main__":
    probe()
