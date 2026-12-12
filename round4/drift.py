"""How much do motions change after 2k? Measure same-case replay, including tied scores."""
import argparse
from collections import defaultdict

import numpy as np

from round1.adapter import JOINT_GROUPS
from round1.codec import check, decode201, sha256


def distance(a, b):
    """SO(3) angular difference in degrees. Use a chord for small displacements."""
    check(a.shape == b.shape and a.shape[-2:] == (3, 3), "different rotations")
    chord = np.linalg.norm(a.astype(float)-b.astype(float), axis=(-1, -2))
    return np.rad2deg(2.*np.arcsin(np.clip(chord/np.sqrt(8.), 0., 1.)))


def comparison(earlier, later):
    """Per-case averages. Do not align root, time or heading."""
    j = np.linalg.norm(later["joints"].astype(float)-earlier["joints"].astype(float), axis=-1)*1000
    r = distance(earlier["pose_mats"], later["pose_mats"])
    groups = np.asarray(JOINT_GROUPS)
    check(j.shape == r.shape and j.shape[1] == 22 and len(j) > 12, "short or wrong skeleton")
    # Omit the 12-frame boundary only for the explicitly labeled diagnostic.
    row = dict(pelvis_mm=j[:, 0].mean(), wrist_mm=j[:, 20:22].mean(),
               joints_mm=j.mean(), lower_deg=r[:, groups == 0].mean(),
               torso_deg=r[:, groups == 1].mean(), head_arm_deg=r[:, groups >= 2].mean(),
               after_boundary_deg=r[12:, groups >= 2].mean())
    check(all(np.isfinite(list(row.values()))), "invalid distance")
    return row


def report(mode):
    from round3.protocol import write
    from .baselines import OUT, PROTOCOL, datasets
    from .evidence import archives
    from .sample import trained
    sets, past = datasets()
    files = {k: sha256(trained(k)[0]) for k in ("pilot", mode)}
    check(files["pilot"] != files[mode], "same delta file")
    m = ["base", "pilot", mode]
    bins, native = defaultdict(list), defaultdict(list)
    for tag, rows in sets.items():
        for h, _, batch, outputs in archives(tag, rows, m):
            for index, row in enumerate(batch):
                group = "explicit" if tag == "explicit" else (tag+"_"+row["condition"])
                src = past[row["prefix_id"] or "P01"]
                raw = {k: outputs[k][index] for k in m}
                if h:
                    check(all(np.array_equal(x[:h], src["hy"]) for x in raw.values()), "history changed")
                decoded = {k: decode201(x[h:], src["rest_joints"]) for k, x in raw.items()}
                diff = comparison(decoded["pilot"], decoded[mode])
                diff["same"] = np.array_equal(raw["pilot"], raw[mode])
                if not h:
                    check(diff["same"] and np.array_equal(raw["base"], raw[mode]),
                          "single-segment drift")
                bins[group].append(diff)
                if row["condition"] == "express":
                    for name in ("pilot", mode):
                        native[(group, name)].append(comparison(decoded["base"], decoded[name]))
    check(sum(map(len, bins.values())) == 1560 and len(bins["primary_no_prefix"]) == 160,
          "incomplete movement report")

    def stats(records):
        a = {k: [float(v) for v in np.percentile([r[k] for r in records], [50, 95])]
             for k in records[0] if k != "same"}
        a.update(n=len(records), exactly_equal=sum(r.get("same", False) for r in records))
        return a
    text = {group: stats(records) for group, records in bins.items()}
    teacher = {}
    for (group, name), records in native.items():
        values = stats(records)
        del values["exactly_equal"]
        teacher.setdefault(group, {})[name] = values
    write(OUT/(mode+"_drift.json"), dict(protocol=PROTOCOL, mode=mode, adapters=files,
          change_from_pilot=text, from_original=teacher, diagnostic=True))
    for name, a in text.items():
        print(name, "equal", a["exactly_equal"], "/", a["n"], "median and P95", flush=True)
        if not name.startswith("swap"):
            for key in ("pelvis_mm", "wrist_mm", "head_arm_deg", "lower_deg"):
                print(key, np.round(a[key], 5))
    print("MOTION_DELTA_VERIFIED", mode, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("extend", "repeat"))
    report(parser.parse_args().mode)
