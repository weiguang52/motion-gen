"""Second-line diagnostics. Kept outside the success criteria and selection."""

from paired import read
from score_base import *


def auxiliary(d):
    local = d["local_rot_mats"][0]
    root = d["global_orient"][0]
    n = len(root)
    native = d["native_rot6d"][0].reshape(n, 22, 3, 2)
    mats = np.concatenate((root[:, None], local[:, 1:]), axis=1)
    mismatch = float(abs(mats[..., :2] - native).max())
    alias = max(
        float(abs(d[k][0] - local[:, j]).max())
        for j, k in [(15, "head_rot_mats"), (20, "left_wrist_rot_mats"), (21, "right_wrist_rot_mats")]
    )
    assert np.isfinite([mismatch, alias]).all() and mismatch < 1.0e-4 and alias < 1.0e-4
    x = d["motion"][0].transpose(2, 0, 1).astype(float)
    delta = 100 * np.linalg.norm(np.diff(x[:, 20:22], axis=0), axis=-1)
    i, j = np.unravel_index(delta.argmax(), delta.shape)
    a = geodesic(local[:-1, 16:22].astype(float), local[1:, 16:22].astype(float)) * 30.0
    return dict(
        alias=alias,
        native_error=mismatch,
        peak_wrist_cm=round(float(delta.max()), 3),
        wrist_peak_frame=int(i + 1),
        wrist_id=int(j + 20),
        shoulder=round(float(a[:, :2].max()), 3),
        elbow=round(float(a[:, 2:4].max()), 3),
        wrist=round(float(a[:, 4:6].max()), 3),
    )


def load_one(p, r):
    buf = (p / "raw" / (r["key"] + ".npy")).read_bytes()
    assert hashlib.sha256(buf).hexdigest() == r["artifact"]
    return check(buf, r["q"], int(r["frames"]), int(r["seed"]))


def quality():
    previous = Path(os.environ["PRIOR"])
    old_rows = {r["key"]: r for r in read(previous / "cases.csv")}
    changed = {r["key"] for r in read("transport.csv")}
    changes = []
    outputs = []
    for cohort, report in (("main", "cases.csv"), ("confirm", "confirm_cases.csv")):
        for r in read(report):
            k = r["key"]
            d = load_one(D, r)
            z = auxiliary(d)
            record = dict(cohort=cohort, key=k, arm=r["arm"], group=r["group"], **z)
            outputs.append(record)
            if k not in changed:
                continue
            v = load_one(previous, old_rows[k])
            init = auxiliary(v)
            before = v["local_rot_mats"][0]
            after = d["local_rot_mats"][0]

            def error(x, y):
                return round(float(np.max(np.abs(x - y))), 8)

            changes.append(
                dict(
                    key=k,
                    first18_rot_error=error(before[:18], after[:18]),
                    last_rot_error=error(before[-1], after[-1]),
                    other_rot_error=error(before[:, :16], after[:, :16]),
                    root_rot_error=error(v["global_orient"], d["global_orient"]),
                    root_mm=round(
                        float(np.max(np.linalg.norm(v["transl"] - d["transl"], axis=-1)) * 1000), 6
                    ),
                    old_shoulder=init["shoulder"],
                    shoulder=z["shoulder"],
                    old_elbow=init["elbow"],
                    elbow=z["elbow"],
                    old_wrist=init["wrist"],
                    wrist=z["wrist"],
                    old_cm=init["peak_wrist_cm"],
                    new_cm=z["peak_wrist_cm"],
                    peak_frame=z["wrist_peak_frame"],
                    was_over_1000=old_rows[k]["shoulder_fail"],
                )
            )
    assert len(outputs) == 4960 and len(changes) == len(changed)
    csvout("speed_details.csv", changes)
    rows = []
    for c in ("main", "confirm"):
        for arm in arms:
            selection = [r for r in outputs if r["arm"] == arm and r["cohort"] == c]
            for g in ["all", "end", "sustain", "floor_end", "front", "side"]:
                items = [r for r in selection if g == "all" or r["group"] == g]
                assert items
                peak = max(items, key=lambda x: x["peak_wrist_cm"])
                rows.append(
                    dict(
                        cohort=c,
                        arm=arm,
                        group=g,
                        count=len(items),
                        max_native_error=max(r["native_error"] for r in items),
                        max_alias_error=max(r["alias"] for r in items),
                        max_elbow=max(r["elbow"] for r in items),
                        max_wrist=max(r["wrist"] for r in items),
                        wrist_cm_median=round(float(np.median([r["peak_wrist_cm"] for r in items])), 3),
                        wrist_cm_p95=round(
                            float(np.percentile([r["peak_wrist_cm"] for r in items], 95)), 3
                        ),
                        wrist_cm_max=peak["peak_wrist_cm"],
                        case_at_max=peak["key"],
                        frame=peak["wrist_peak_frame"],
                    )
                )
    csvout("geometry.csv", rows)
    print("Geometry rechecked", len(outputs), "transported", len(changes))
    for t in rows:
        if t["group"] == "all":
            print(
                "cohort, arm, wrist p95/max cm, max elbow/wrist deg/s",
                *(
                    t[f]
                    for f in ("cohort", "arm", "wrist_cm_p95", "wrist_cm_max", "max_elbow", "max_wrist")
                )
            )


if __name__ == "__main__":
    quality()
