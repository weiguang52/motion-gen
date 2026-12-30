"""Build a public, review-only bundle from a completed diagnostic run.

Only aggregate values, prompt IDs, anonymized case data and the quantized review
pages leave the run directory. Never bundle model files, NPY or worker metadata.
"""

import csv
import gzip
import io
import re
from paired import read, h
from common import *
from score_base import task_family

PUBLIC = D / "release"
FILES = [
    "audit.py",
    "common.py",
    "confirm.py",
    "driver.py",
    "entry.py",
    "legacy.py",
    "legacy_metrics.py",
    "pack.py",
    "paired.py",
    "policy.py",
    "score_base.py",
    "seated.py",
    "test_policy.py",
    "test_transport.py",
    "transport.py",
    "stage.sh",
    "viewer.in.html",
    "publish.py",
    "verify.py",
    "quality.py",
    "arm6_run.py",
    "arm6_score.py",
    "arms.in.html",
    "floor_core.py",
    "old_surface.py",
    "contact.py",
    "contact.in.html",
    "diagonal.in.html",
    "diagonal.py",
    "archive_delta.py",
]
HARD = ("seam_fail", "deep", "shoulder_fail")


def write_bytes(target, payload):
    dst = PUBLIC / target
    assert dst.resolve().is_relative_to(PUBLIC.resolve())
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(payload)


def write_csv(target, items):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(items[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(items)
    value = buf.getvalue().encode("utf-8-sig")
    write_bytes(target, gzip.compress(value, mtime=0) if target.endswith(".gz") else value)


def file_csv(name):
    write_csv(name, read(name))


def num(r, k):
    return int(r[k])


def summaries(records, cohort, order):
    blocks = []
    names = [
        ("both", "P4 P5 L4 L5", "both"),
        ("strict", "P4 P5 L4 L5", "strict"),
        ("short", "P4 L4", "both"),
        ("compound", "P5 L5", "both"),
        ("raised", "P5 L5", "wave"),
        ("outstretched", "P5 L5", "side_hold"),
        ("greeting", "P1 P2 P3 L1 L2 L3", "success"),
        ("sustained", "SR SL FSR FSL", "success"),
        ("standing-continuous", "SR SL", "success"),
        ("floor-continuous", "FSR FSL", "success"),
        ("floor-end", "FTR FTL", "success"),
        ("floor-moving", "FTR FTL", "wave"),
        ("legacy-greetings", "GR GL FGR FGL", "success"),
        ("point-forward", "CR CL DR DL HR HL", "success"),
        ("forward-no-tail", "CR CL HR HL", "success"),
        ("point-drop", "DR DL", "front_low"),
        ("reach", "BR BL", "success"),
        ("side-order", "AR AL ER EL", "success"),
        ("stand-core", " ".join(q for q in prompts if task_family(q) == "stand_core"), "success"),
        ("floor-core", " ".join(q for q in prompts if task_family(q) == "floor_core"), "success"),
    ]
    counts = [
        "success",
        "wave",
        "both",
        "strict",
        "lower",
        "side_hold",
        "sustain",
        "wrong_only",
        "retained",
        *HARD,
    ]
    for label, ids, metric in names:
        qs = [q for q in ids.split() if q in order]
        if not qs:
            continue
        for f in (90, 180):
            for a in arms:
                y = [r for r in records if r["q"] in qs and r["arm"] == a and num(r, "frames") == f]
                assert len(y) == len(qs) * 10
                out = dict(
                    cohort=cohort,
                    test=label,
                    ids=" ".join(qs),
                    seconds=f // 30,
                    arm=a,
                    total=len(y),
                    criterion=metric,
                    hits=sum(num(r, metric) for r in y),
                )
                out.update({k: sum(num(r, k) for r in y) for k in counts})
                for cm in (6, 10):
                    out[f"both{cm}"] = sum(num(r, "lower") and num(r, f"legs{cm}") >= 3 for r in y)
                blocks.append(out)
    return blocks


def phase_pairs(data):
    """Compare the release switch on a fixed calibrated retrieval, all three seed sets."""
    cohort = {s: c for c, seeds0 in (("main", seeds), ("confirm", holdout)) for s in seeds0}
    rows = data + read("arm6/control/signals.csv")
    relevant = [
        r for r in rows if r["q"] in ("P4", "P5", "L4", "L5", "FTR", "FTL") and r["arm"] in ("R", "RT")
    ]
    blocks = {}
    for r in relevant:
        key = int(r["seed"]), r["q"], int(r["frames"])
        cell = blocks.setdefault(key, {})
        assert r["arm"] not in cell
        cell[r["arm"]] = r
    assert len(relevant) == 720 and len(blocks) == 360
    results = []
    for (s, q, n), pair in blocks.items():
        r, t = pair["R"], pair["RT"]
        assert (r["release"], t["release"]) == ("0", "1")
        assert all(r[k] == t[k] for k in ("prompt", "prefix", "key_id", "axis", "redirect"))
        assert abs(float(r["trust"]) - float(t["trust"])) < 1e-5
        out = dict(
            cohort=cohort.get(s, "fresh"),
            q=q,
            seed=s,
            seconds=n // 30,
            wave_change=int(t["wave"]) - int(r["wave"]),
        )
        for a, r in pair.items():
            for k in (
                "wave",
                "lower",
                "both",
                "strict",
                "high_frames",
                "onset",
                "last_high",
                "width_cm",
                "legs6",
                "legs",
                "legs10",
                "end_cm",
                "side_hold",
            ):
                out[a + "_" + k] = r[k]
        results.append(out)
    write_csv("phase_pairs.csv", results)


def measurements():
    main = read("cases.csv")
    confirm = read("confirm_cases.csv")
    assert len(main) == 3840 and len(confirm) == 1120
    data = main + confirm
    phase_pairs(data)
    check = {r["key"]: r for r in data}
    assert len(check) == 4960
    write_csv("overview.csv", summaries(main, "main", prompts) + summaries(confirm, "confirm", extra))
    pfx = sorted({r["prefix"] for r in data} - {"N01"})
    assert len(pfx) == 2
    names = {"N01": "N01", pfx[0]: "floor-A", pfx[1]: "floor-B"}
    keep = [k for k in main[0] if k not in ("artifact", "prompt", "motion_hash")]
    safe = []
    for a in arms:
        out = []
        for r in data:
            if r["arm"] != a:
                continue
            q = r["q"]
            n, s = num(r, "frames"), num(r, "seed")
            assert r["prompt"] == prompts[q]
            c = check[name("C", q, n, s)]
            prev = check[name("R" if "R" in a else "C", q, n, s)]
            if not num(r, "release"):
                assert r["motion_hash"] == prev["motion_hash"]
            assert r["prefix"] == c["prefix"]
            if r["group"] == "sustain":
                assert not num(r, "release")
            item = {k: r[k] for k in keep}
            item["prefix"] = names[r["prefix"]]
            item["same_as_C"] = int(r["motion_hash"] == c["motion_hash"])
            for k in ("key_weight", "prior_weight", "trust", "original_trust", "part_l", "part_r"):
                item[k] = round(float(r[k]), 7)
            out.append(item)
        write_csv("cases/" + a + ".csv", out)
        for cohort in ("main", "confirm"):
            z = [r for r in out if (r["set"] == "confirm") == (cohort == "confirm")]
            safe.append(
                dict(
                    arm=a,
                    cohort=cohort,
                    clips=len(z),
                    **{
                        k: sum(num(r, k) for r in z)
                        for k in ("redirect", "axis", "release", "same_as_C", *HARD)
                    },
                    max_seam=max(float(r["seam_deg_s"]) for r in z),
                    max_joint_cm=max(float(r["joint_cm"]) for r in z),
                    max_root_cm=max(float(r["root_cm"]) for r in z),
                    min_mesh_cm=min(float(r["min_cm"]) for r in z),
                    max_shoulder=max(float(r["shoulder_deg_s"]) for r in z),
                    max_fk_mm=max(float(r["fk_mm"]) for r in z),
                )
            )
    write_csv("physical.csv", safe)
    source = Path(os.environ["PRIOR"])
    initial = read(source / "cases.csv")
    assert len(initial) == 3840
    write_csv("before_speed.csv", summaries(initial, "pre", prompts))
    for k in (
        "by_prompt",
        "paired",
        "confirm_by_prompt",
        "transport",
        "seated",
        "geometry",
        "speed_details",
        "arm6_summary",
        "arm6_trials",
        "floor_summary",
        "penetration",
        "input_state",
        "diagonal",
        "archive_delta",
        "support_delta",
    ):
        file_csv(k + ".csv")
    bank = json.loads(sorted((D / "logs").glob("r*/captions.json"))[0].read_text())
    ids = sorted({num(r, k) for r in data for k in ("prior_top", "key_id")})
    write_csv("retrieved.csv", [dict(index=i, text=bank[i]) for i in ids])
    return safe


def history():
    records = read("legacy_all.csv")
    assert len(records) == 10144
    ref = {x["case"]: x for x in records if x["arm"] == "C"}
    names = {k: i for i, k in enumerate(ref, 1)}
    paths = {}
    out = []
    for x in records:
        label = (x["group"], x["chain"])
        paths.setdefault(label, len(paths) + 1)
        row = dict(arm=x["arm"], idx=names[x["case"]], chain=paths[label])
        for key in (
            "group",
            "turn",
            "phase",
            "action",
            "frames",
            "seed",
            "structure",
            "task",
            "complete",
            "seam_fail",
            "seam_deg_s",
            "joint_cm",
            "root_cm",
            "shoulder_fail",
            "shoulder_deg_s",
            "deep",
            "min_cm",
            "fk_mm",
        ):
            row[key] = x[key]
        assert re.fullmatch("[A-Za-z0-9_+.-]+", row["action"])
        row["same_pose_as_C"] = int(x["motion"] == ref[x["case"]]["motion"])
        out.append(row)
    write_csv("history.csv.gz", out)
    file_csv("legacy_summary.csv")
    return read("legacy_summary.csv")


def performance():
    file_csv("startup.csv")
    file_csv("latency.csv")
    z = read("timing.csv")
    assert len(z) == 1536
    clean = [{k: v for k, v in r.items() if k != "hash"} for r in z]
    write_csv("timing.csv", clean)
    by = {(r["kind"], r["arm"], r["group"], r["hot"], r["i"]): r for r in z}
    assert len(by) == len(z)
    pairs = []
    for a in arms:
        for group in ("stock", "focus"):
            for hot in ("0", "1"):
                for t in ("all", "timing", "both"):
                    rows = [
                        r
                        for r in z
                        if r["arm"] == a
                        and r["hot"] == hot
                        and r["group"] == group
                        and t in ("both", r["kind"])
                    ]
                    delta = []
                    for r in rows:
                        ref = by[(r["kind"], "C", group, hot, r["i"])]
                        assert ref["seed"] == r["seed"] and ref["frames"] == r["frames"]
                        delta.append(float(r["ms"]) - float(ref["ms"]))
                    lat = [float(r["ms"]) for r in rows]
                    pairs.append(
                        dict(
                            arm=a,
                            group=group,
                            hot=hot,
                            run=t,
                            n=len(rows),
                            p50_ms=round(float(np.median(lat)), 3),
                            p95_ms=round(float(np.percentile(lat, 95)), 3),
                            paired_p50_delta_ms=round(float(np.median(delta)), 3),
                            paired_p95_delta_ms=round(float(np.percentile(delta, 95)), 3),
                        )
                    )
    write_csv("paired_latency.csv", pairs)


def publish():
    assert not PUBLIC.is_symlink()
    PUBLIC.mkdir(exist_ok=True)
    # Keep Git checkouts byte-identical on both Windows and Linux.
    write_bytes(".gitattributes", b"* text=auto eol=lf\n*.gz -text -diff\n")
    for f in FILES:
        p = D / f
        assert p.suffix in {".html", ".py", ".sh"} and not p.is_symlink()
        write_bytes("code/" + f, p.read_bytes())
    safety = measurements()
    legacy = history()
    write_csv("floor_core.csv.gz", read("floor_core.csv"))
    performance()
    for p in ("plan.json", "focus.html", "controls.html", "arms.html", "contact.html", "diagonal.html"):
        write_bytes(p, (D / p).read_text().rstrip().encode() + b"\n")
    run = json.loads((D / "lock.json").read_text())
    assert run["sha"] == h(D / "plan.json")
    for name, value in run["files"].items():
        assert h(D / name) == value
    extra = {}
    for kind in ("matched", "control", "fresh"):
        p = D / "arm6" / kind
        side = json.loads((p / "plan.json").read_text())
        meta = json.loads((p / "lock.json").read_text())
        assert h(p / "plan.json") == meta["sha"] and side["source_sha256"] == h(D / "arm6_run.py")
        assert all(h(p / f) == v for f, v in meta["files"].items())
        extra[kind] = dict(configuration=side, code=meta["files"])
    write_bytes("arm6_plan.json", (json.dumps(extra, ensure_ascii=False, indent=2) + "\n").encode())
    reference = json.loads(sorted((D / "logs").glob("r*/ref.json"))[0].read_text())
    assert reference["stage"] == "b18"
    profile = dict(
        adapter=reference["sha"],
        checkpoint=reference["base"],
        variant=reference["variant"],
        stage=reference["stage"],
        slots=200,
        launches=16,
        runner=run["files"],
        manifest_sha256=run["sha"],
        branch_base=json.loads((D / "plan.json").read_text())["branch_base"],
    )
    write_bytes("provenance.json", (json.dumps(profile, indent=2) + "\n").encode())
    totals = {
        key: sum(int(x[key]) for x in safety) + sum(int(x[key]) for x in legacy if x["group"] == "all")
        for key in HARD
    }
    print("Main + confirmation + standing + natural + floor primary:", totals)
    for k in HARD:
        totals[k] += sum(num(r, k) for r in read("floor_core.csv") if r["group"] != "primary")
    print("Main, confirmation and full historical core (primary counted once):", totals)
    index = {
        str(p.relative_to(PUBLIC)): h(p)
        for p in sorted(PUBLIC.rglob("*"))
        if p.is_file() and p.name not in ("SHA256SUMS", "README.md")
    }
    write_bytes("SHA256SUMS", "".join(v + "  " + k + "\n" for k, v in index.items()).encode())
    print("Review bundle", len(index), "indexed artifacts")


if __name__ == "__main__":
    publish()
