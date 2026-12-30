"""All-samples statistics; keep repeated generations with the same seed together."""

from common import *
from score_base import csvout, task_family
import csv
import collections
from functools import lru_cache


def read(f):
    with open(D / f, encoding="utf-8-sig") as fd:
        return list(csv.DictReader(fd))


def h(x):
    return hashlib.sha256(x.read_bytes()).hexdigest()


@lru_cache(maxsize=8)
def resample(k, split):
    rng = np.random.default_rng(1302)
    if split:
        assert k == 10
        return np.column_stack([rng.integers(0, 5, (50000, 5)), rng.integers(5, 10, (50000, 5))])
    return rng.integers(0, k, (50000, k))


def intervals(a):
    scale = np.array(a, dtype=float)
    vals = scale[resample(len(scale), len(scale) == 10)].mean(axis=1)
    return [round(float(x * 100), 1) for x in np.percentile(vals, [2.5, 97.5])]


def reports():
    data = read("cases.csv")
    cells = {(r["q"], int(r["frames"]), int(r["seed"])): {} for r in data}
    for r in data:
        k = r["q"], int(r["frames"]), int(r["seed"])
        assert r["arm"] not in cells[k]
        cells[k][r["arm"]] = r
    assert len(cells) == 960 and all(set(v) == set(arms) for v in cells.values())
    for k, v in cells.items():
        for a, d in v.items():
            assert d["prefix"] == v["C"]["prefix"] and d["prompt"] == prompts[k[0]]
            if d["release"] == "0":
                assert d["motion_hash"] == v["R" if "R" in a else "C"]["motion_hash"], k
            if a in ("C", "T"):
                assert d["redirect"] == d["axis"] == "0" and d["trust"] == d["original_trust"]
            if d["group"] == "sustain":
                assert d["release"] == "0"
            if a in ("C", "R"):
                assert d["release"] == "0"
    tests = [
        ("short", ["P4", "L4"], "both"),
        ("long", ["P5", "L5"], "both"),
        ("compounds", ["P5", "L5"], "wave"),
        ("compounds", ["P5", "L5"], "side_hold"),
        ("end", ["P4", "P5", "L4", "L5"], "both"),
        ("end", ["P4", "P5", "L4", "L5"], "strict"),
        ("end", ["P4", "P5", "L4", "L5"], "wave"),
        ("end", ["P4", "P5", "L4", "L5"], "lower"),
        ("end", ["P4", "P5", "L4", "L5"], "clean_both"),
        ("end", ["P4", "P5", "L4", "L5"], "side_hold"),
    ]
    for g in [
        "side",
        "front",
        "greeting",
        "sustain",
        "legacy_greet",
        "floor_end",
        "floor_core",
        "stand_core",
    ]:
        qs = [q for q in prompts if task_family(q) == g]
        tests.append((g, qs, "success"))
    tests.extend(
        [
            ("sustain-stand", ["SR", "SL"], "sustain"),
            ("sustain-floor", ["FSR", "FSL"], "sustain"),
            ("reach", ["BR", "BL"], "success"),
            ("point-front", ["CR", "CL", "DR", "DL", "HR", "HL"], "success"),
            ("point-return", ["DR", "DL"], "front_low"),
            ("floor-gesture", ["FTR", "FTL"], "wave"),
        ]
    )
    stats = []
    for g, qs, field in tests:
        for n in [90, 180, 0]:
            for split, S in [("all", seeds), ("old", old), ("new", new)]:
                for arm in arms:
                    pairs = np.array(
                        [
                            [
                                (int(v[arm][field]), int(v["C"][field]))
                                for (q, l, i), v in cells.items()
                                if q in qs and i == s and n in (0, l)
                            ]
                            for s in S
                        ]
                    )
                    a, c = pairs[..., 0], pairs[..., 1]
                    diff = (a - c).mean(axis=1)
                    lo, hi = intervals(diff)
                    stats.append(
                        dict(
                            group=g,
                            metric=field,
                            seconds=n // 30,
                            seeds=split,
                            arm=arm,
                            hits=int(a.sum()),
                            total=a.size,
                            C=int(c.sum()),
                            gain=int((a > c).sum()),
                            loss=int((a < c).sum()),
                            delta_pp=round(100 * diff.mean(), 1),
                            lo95_pp=lo,
                            hi95_pp=hi,
                        )
                    )
    csvout("paired.csv", stats)
    by_side = []
    for a in arms:
        arr = [r for r in data if r["arm"] == a]
        by_side.append(
            dict(
                arm=a,
                clips=len(arr),
                **{
                    k: sum(int(r[k]) for r in arr)
                    for k in ["release", "redirect", "axis", "seam_fail", "deep", "shoulder_fail"]
                },
                max_seam=max(float(r["seam_deg_s"]) for r in arr),
                max_distance_cm=max(float(r["joint_cm"]) for r in arr),
                max_root_cm=max(float(r["root_cm"]) for r in arr),
                min_mesh_cm=min(float(r["min_cm"]) for r in arr),
                max_shoulder=max(float(r["shoulder_deg_s"]) for r in arr),
                max_fk_mm=max(float(r["fk_mm"]) for r in arr),
                equal_to_C=sum(v[a]["motion_hash"] == v["C"]["motion_hash"] for v in cells.values())
            )
        )
    csvout("safety.csv", by_side)
    for r in by_side:
        print(r)
    return stats


if __name__ == "__main__":
    select = reports()
    for r in select:
        if r["seeds"] == "all" and r["arm"] == "RT" and r["seconds"] == 0:
            print(r["group"], r["metric"], r["C"], r["hits"], r["total"], r["gain"], r["loss"])
