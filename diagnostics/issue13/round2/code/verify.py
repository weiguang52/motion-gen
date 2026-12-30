"""Use Python 3.10+ and the standard library to check a downloaded report."""

import base64
import csv
import gzip
import hashlib
import io
import json
import math
import re
import struct
import sys
from pathlib import Path

ARM = ("C", "R", "T", "RT")
HARD = ("seam_fail", "deep", "shoulder_fail")


def read(p):
    b = p.read_bytes()
    if p.suffix == ".gz":
        b = gzip.decompress(b)
    return list(csv.DictReader(io.StringIO(b.decode("utf-8-sig"))))


PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]


def check_parent_tables(root):
    files = [
        "focus.html",
        "controls.html",
        "arms.html",
        "diagonal.html",
        "code/viewer.in.html",
        "code/arms.in.html",
        "code/diagonal.in.html",
    ]
    for path in files:
        html = (root / path).read_text(encoding="utf-8")
        tables = re.findall(r"parents\s*=\s*(\[[^\]]+\])", html)
        assert len(tables) == 1 and json.loads(tables[0]) == PARENTS, path
    print("Checked parent links on all rendered joints and wrist chains.")


def check_links(blob, frames):
    """Decode every channel; allow 2 mm quantization at both ends of a bone."""
    assert len(blob) == frames * 78 * 2
    from itertools import accumulate

    xyz = [list(accumulate(u)) for u in struct.iter_unpack("<" + "h" * frames, blob)]
    for j in range(1, 26):
        p = PARENTS[j] if j < 22 else 20 + (j - 22) // 2
        a, b, c = xyz[j * 3 : j * 3 + 3]
        x, y, z = xyz[p * 3 : p * 3 + 3]
        dist = [
            math.sqrt((a[t] - x[t]) ** 2 + (b[t] - y[t]) ** 2 + (c[t] - z[t]) ** 2) for t in range(frames)
        ]
        assert 2.0 < min(dist) and max(dist) < 350, (j, p, min(dist), max(dist))
        assert max(dist) - min(dist) < 5.0, (j, p, min(dist), max(dist))
        if j >= 22:
            assert max(abs(d - 50) for d in dist) < 2.1, (j, p)


def check_index(root):
    expected = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert name not in expected and re.fullmatch("[a-zA-Z0-9_./-]+", name)
        p = root / name
        assert p.resolve().is_relative_to(root) and not p.is_symlink()
        assert name == ".gitattributes" or p.suffix in (
            ".md",
            ".html",
            ".csv",
            ".json",
            ".gz",
            ".py",
            ".sh",
        )
        assert hashlib.sha256(p.read_bytes()).hexdigest() == digest, name
        expected[name] = digest
    found = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and p.name not in ("README.md", "SHA256SUMS")
    }
    assert found == set(expected), found ^ set(expected)
    meta = json.loads((root / "provenance.json").read_text())
    assert meta["stage"] == "b18" and meta["slots"] == 200 and meta["launches"] == 16
    for f, dg in meta["runner"].items():
        assert expected["code/" + f] == dg, f
    assert (
        hashlib.sha256((root / "plan.json").read_bytes().rstrip(b"\n")).hexdigest()
        == meta["manifest_sha256"]
    )
    extra = json.loads((root / "arm6_plan.json").read_text(encoding="utf-8"))
    assert set(extra) == {"matched", "fresh", "control"}
    for variant, details in extra.items():
        config = details["configuration"]
        assert config["source_sha256"] == expected["code/arm6_run.py"]
        assert config["metric"] == ("shoulders" if variant == "control" else "arm6")
        for f, value in details["code"].items():
            if f == "transport.py" and variant != "control":
                assert value == extra["fresh"]["code"][f] != expected["code/" + f]
            else:
                assert value == expected["code/" + f], f
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    assert extra["matched"]["configuration"]["seeds"] == plan["old"] + plan["new"]
    assert extra["matched"]["configuration"]["extra_seeds"] == plan["extra_seeds"]
    fresh = extra["fresh"]["configuration"]["seeds"]
    assert len(fresh) == 10 and fresh == extra["control"]["configuration"]["seeds"]
    assert (
        len(set(fresh + plan["development_seeds"] + plan["extra_seeds"] + plan["old"] + plan["new"]))
        == 42
    )
    return plan


def checked_cases(root, plan):
    assert plan["arms"] == list(ARM) and plan["frames"] == [90, 180] and plan["transport"] == "1"
    primary = plan["old"] + plan["new"]
    valid = plan["extra_seeds"]
    assert len(set(primary + valid + plan["development_seeds"])) == 32
    assert len(plan["prompts"]) == 48 and len(plan["extra_prompts"]) == 14
    data = {}
    for a in ARM:
        records = read(root / "cases" / (a + ".csv"))
        assert len(records) == 1240
        for r in records:
            f, s, q = int(r["frames"]), int(r["seed"]), r["q"]
            confirm = r["set"] == "confirm"
            key = f"{a}_{q}_{f}_{s}"
            assert key == r["key"] and key not in data and r["arm"] == a and f in (90, 180)
            assert q in (plan["extra_prompts"] if confirm else plan["prompts"])
            assert s in (valid if confirm else primary)
            assert confirm or r["set"] == ("old" if s in plan["old"] else "new")
            assert r["prefix"] == (
                "floor-" + "AB"[(valid if confirm else primary).index(s) % 2]
                if q.startswith("F")
                else "N01"
            )
            assert int(r["wave"]) == int(int(r["legs"]) >= 3)
            assert int(r["both"]) == int(r["lower"]) * int(r["wave"])
            assert int(r["strict"]) == int(r["last10_low"]) * int(r["clean_both"])
            assert int(r["success"]) == int(r["criterion"]) * int(r["retained"])
            assert not int(r["release"]) or ("T" in a and r["group"] != "sustain")
            assert "R" in a or int(r["redirect"]) == int(r["axis"]) == 0
            assert all(
                math.isfinite(float(r[k]))
                for k in ("fk_mm", "min_cm", "seam_deg_s", "shoulder_deg_s", "end_cm")
            )
            data[key] = r
    assert len(data) == 4960
    for rec in read(root / "overview.csv"):
        qs = set(rec["ids"].split())
        cohort = rec["cohort"]
        sample = [
            r
            for r in data.values()
            if r["arm"] == rec["arm"]
            and r["q"] in qs
            and (cohort == "confirm") == (r["set"] == "confirm")
            and int(r["frames"]) == 30 * int(rec["seconds"])
        ]
        assert len(sample) == int(rec["total"]) == 10 * len(qs)
        assert int(rec["hits"]) == sum(int(r[rec["criterion"]]) for r in sample)
        for col in (
            "wave",
            "both",
            "strict",
            "lower",
            "side_hold",
            "sustain",
            "wrong_only",
            "retained",
            *HARD,
        ):
            assert sum(int(r[col]) for r in sample) == int(rec[col])
    refs = [float(t["same_ref_mm"]) for t in data.values() if t["same_ref_mm"] != ""]
    assert not refs or max(refs) < 0.1
    print("Matched trials:", len(data), "round-1 comparisons:", len(refs))
    return data


def checked_history(root):
    history = read(root / "history.csv.gz")
    assert len(history) == 10144
    for a in ARM:
        records = [x for x in history if x["arm"] == a]
        assert len({r["idx"] for r in records}) == len(records) == 2536
        for g, n in [("standing", 1856), ("natural", 80), ("floor", 600)]:
            assert sum(x["group"] == g for x in records) == n
    base = {x["idx"]: x for x in history if x["arm"] == "C"}
    for x in history:
        assert all(
            x[k] == base[x["idx"]][k]
            for k in ("turn", "chain", "group", "action", "phase", "frames", "seed")
        )
    for r in read(root / "legacy_summary.csv"):
        v = [
            x
            for x in history
            if x["arm"] == r["arm"]
            and r["phase"] in ("all", x["phase"])
            and r["group"] in ("all", x["group"])
        ]
        assert len(v) == int(r["count"]) and int(r["scored"]) == sum(x["task"] != "" for x in v)
        assert sum(int(x["task"] or 0) for x in v) == int(r["hits"])
        for k in ("structure", *HARD):
            assert sum(int(x[k]) for x in v) == int(r[k])
    print("Matched historical replays:", len(history))
    return history


def checked_timing(root):
    times = read(root / "timing.csv")
    launches = read(root / "startup.csv")
    assert len(times) == 1536 and len(launches) == 8
    assert {(r["arm"], r["kind"]) for r in launches} == {(a, k) for a in ARM for k in ("all", "timing")}
    assert all(int(r["launches"]) == 16 and float(r["max_mm"]) < 1 for r in launches)
    assert all(
        x["slots"] == "200" and x["launches"] == "16" and 0 < float(x["ms"]) < 120000 for x in times
    )
    for a in ARM:
        for k in ("all", "timing"):
            for g, n in (("stock", 80), ("focus", 16)):
                rows = [x for x in times if x["arm"] == a and x["group"] == g and x["kind"] == k]
                assert len(rows) == len({(x["hot"], x["i"]) for x in rows}) == 2 * n
                assert sum(int(x["hot"]) for x in rows) == n
    print("Loopback samples:", len(times), "independent launches:", len(launches))


def page(path, n, data, plan):
    html = path.read_text(encoding="utf-8")
    assert not re.search(r"<(?:script|iframe|video|img)\b[^>]*\bsrc=", html, re.I)
    encoded = re.search(r'id="payload">([A-Za-z0-9+/=]+)</script>', html).group(1)
    package = json.loads(gzip.decompress(base64.b64decode(encoded, validate=True)))
    assert len(package["x"]) == n
    third = package.get("third", [])
    all_rows = read(path.parent / "arm6_trials.csv") if third else []
    d3 = {
        f"{r['arm']}_{r['q']}_{int(r['seconds'])*30}_{r['seed']}": r
        for r in all_rows
        if r["cohort"] == "fresh" and r["arm"] in ARM and r["q"] in package["prompts"]
    }
    if path.name == "focus.html":
        assert set(third) == {int(r["seed"]) for r in d3.values()}
        assert set(package["extra"]) == set(plan["extra_seeds"])
        assert len(d3) == package["thirdCount"] == 320
    else:
        assert not third
    assert package["seeds"] == plan["old"] + plan["new"]
    assert all(plan["prompts"][q] == v for q, v in package["prompts"].items())
    seen = set()
    for k, r in package["x"].items():
        a, rest = k.split("_", 1)
        q, f, s = rest.rsplit("_", 2)
        f = int(f)
        assert (
            f in (90, 180)
            and q in package["prompts"]
            and int(s) in package["seeds"] + package["extra"] + third
        )
        m = dict(zip(package["names"], r, strict=True))
        assert 0 <= m["peak"] < f and str(int(m["key_id"])) in package["lookup"]
        assert 0 <= m["pose"] < len(package["poses"])
        if int(s) in third:
            source = d3.pop(k)
            for field in ("success", "both", "lower", "wave", "strict", "side_hold", "release", *HARD):
                assert int(source[field]) == m[field], (field, k)
        elif a in ARM:
            source = data[k]
            for field in package["names"][2:]:
                assert abs(float(source[field]) - m[field]) < 0.0001, (field, k)
        else:
            assert a in ("T0", "RT0") and q in ("P4", "L4", "P5", "L5")
        key = (m["pose"], f)
        if key in seen:
            continue
        seen.add(key)
        raw = base64.b64decode(package["poses"][m["pose"]], validate=True)
        check_links(raw, f)
        for channel in struct.iter_unpack("<" + "h" * f, raw):
            cur = 0
            for diff in channel:
                cur += diff
                assert abs(cur) < 4500
    assert not d3
    assert len(seen) == len(package["poses"])
    print(path.name, len(package["x"]), "cases /", len(seen), "unique renderings")


def check_extra_study(root):
    rec = read(root / "arm6_trials.csv")
    assert len(rec) == 2640
    data = {(r["cohort"], r["q"], int(r["seconds"]), int(r["seed"]), r["arm"]): r for r in rec}
    assert len(data) == len(rec)
    pairs = read(root / "phase_pairs.csv")
    assert len(pairs) == 360
    seen = set()
    for p in pairs:
        key = (p["cohort"], p["q"], int(p["seconds"]), int(p["seed"]))
        assert key not in seen
        seen.add(key)
        for a in ("R", "RT"):
            r = data[key + (a,)]
            for k in ("wave", "lower", "both", "strict", "legs", "end_cm", "side_hold"):
                assert float(p[a + "_" + k]) == float(r[k])
            assert int(p[a + "_wave"]) == int(int(p[a + "_legs"]) >= 3)
            assert int(p[a + "_high_frames"]) <= key[2] * 30
        assert int(p["wave_change"]) == int(p["RT_wave"]) - int(p["R_wave"])
    missing = set()
    for name, n in [("main", 960), ("confirm", 720), ("fresh", 960)]:
        z = [r for r in rec if r["cohort"] == name]
        assert len(z) == n
        for a in ("C", "R", "T", "T6", "RT", "RT6"):
            assert len([r for r in z if r["arm"] == a]) == n // 6
    for key, r in data.items():
        c, q, s, seed, a = key
        if not a.endswith("6"):
            continue
        base = data[c, q, s, seed, a[:-1]]
        assert base["release"] == r["release"] == "1"
        assert float(r["max_preserved_error"]) < 1.0e-4
        fields = ("success", "front_low") if q in ("DR", "DL") else ("both", "strict", "success")
        if any(max(float(x["elbow"]), float(x["wrist"])) > 1000 for x in (r, base)) or any(
            r[k] != base[k] for k in fields
        ):
            missing.add(key)
    for r in read(root / "arm6_summary.csv"):

        def group(q):
            return "floor" if q.startswith("F") else "front" if q.startswith("D") else "end"

        part = [
            p
            for p in rec
            if p["cohort"] == r["cohort"]
            and p["arm"] == r["arm"]
            and r["seconds"] in ("0", p["seconds"])
            and r["group"] in ("all", group(p["q"]))
        ]
        assert len(part) == int(r["n"])
        assert all(
            sum(int(p[k]) for p in part) == int(r[k]) for k in ("success", "both", "strict", *HARD)
        )
        for field, out in [("after18", "after18_over"), ("before18", "before18_over")]:
            assert sum(float(p[field]) > 1000 for p in part) == int(r[out])
    html = (root / "arms.html").read_text(encoding="utf-8")
    assert not re.search(r"<(?:script|iframe|video|img)\b[^>]*\bsrc=", html, re.I)
    payload = re.search(r'id="payload">([A-Za-z0-9+/=]+)</script>', html).group(1)
    items = json.loads(gzip.decompress(base64.b64decode(payload, validate=True)))
    for sample in items:
        left, right = sample["rows"]
        assert left["arm"] + "6" == right["arm"] and len(sample["points"]) == 2
        for v, b in zip(sample["rows"], sample["points"]):
            key = v["cohort"], v["q"], v["seconds"], v["seed"], v["arm"]
            assert all(str(y) == data[key][x] for x, y in v.items())
            check_links(base64.b64decode(b, validate=True), v["seconds"] * 30)
        missing.remove(key)
    assert not missing
    print(
        "Arm sensitivity",
        len(rec),
        "observations including matched controls,",
        len(items),
        "flagged pairs available in HTML",
    )


def check_floor(root):
    z = read(root / "floor_core.csv.gz")
    details = read(root / "penetration.csv")
    assert len(z) == 8064
    keyed = {(r["arm"], r["idx"]): r for r in z}
    assert len(keyed) == len(z)
    expected = {(r["arm"], r["idx"]) for r in z if int(r["deep"])}
    assert len(expected) == len(details) == len(set((r["arm"], r["idx"]) for r in details))
    for r in details:
        k = r["arm"], r["idx"]
        assert k in expected
        assert abs(float(r["min_cm"]) - float(keyed[k]["min_cm"])) < 0.002
        assert float(r["worker_delta_cm"]) < 0.002
        assert int(r["inherited_hand"]) == int(float(r["input_hand_cm"]) < -5.0)
    for a in ARM:
        part = [r for r in z if r["arm"] == a]
        assert len(part) == 2016
        assert sum(int(r["reference"]) for r in part) == 1979
        assert sum(int(r["reference_deep"]) for r in part) == 75
        primary = [r for r in read(root / "history.csv.gz") if r["arm"] == a and r["group"] == "floor"]
        assert len(primary) == 600
        for k in ("task", *HARD):
            assert sum(int(r[k]) for r in primary) == sum(
                int(r[k]) for r in part if r["group"] == "primary"
            )
        for r in part:
            c = keyed["C", r["idx"]]
            assert all(c[k] == r[k] for k in ("group", "action", "turn", "reference", "reference_deep"))
            assert int(r["added"]) == int(r["deep"] > c["deep"])
            assert int(r["cleared"]) == int(r["deep"] < c["deep"])
        for r in read(root / "floor_summary.csv"):
            if r["arm"] != a:
                continue
            sample = [v for v in part if r["group"] in ("all", v["group"])]
            assert len(sample) == int(r["n"])
            for k in ("task", "same_as_C", "reference_deep", "gain", "loss", "added", "cleared", *HARD):
                assert sum(int(v[k]) for v in sample) == int(r[k])
    archived = read(root / "archive_delta.csv")
    assert len(archived) == len({r["idx"] for r in archived}) == 2016
    for r in archived:
        v = keyed["C", r["idx"]]
        assert all(v[k] == r[k] for k in ("group", "action", "turn"))
        assert int(r["changed_task"]) == int(v["task"] != v["reference"])
        assert int(r["changed_deep"]) == int(v["deep"] != v["reference_deep"])
        assert 0 <= int(r["peak_frame"]) < int(r["frames"])
        assert 0 <= int(r["peak_joint"]) < 22 and float(r["input_max_mm"]) >= 0
        assert 0 <= float(r["mean_mm"]) <= float(r["output_max_mm"]) < 3000
        assert (
            abs(
                float(r["absolute_mesh_min_delta_cm"])
                - abs(float(v["min_cm"]) - float(v["archived_min_cm"]))
            )
            < 0.0001
        )
    matched = read(root / "support_delta.csv")
    assert len(matched) == len(archived)
    for a, b in zip(archived, matched, strict=True):
        assert all(
            a[k] == b[k]
            for k in ("idx", "group", "action", "turn", "frames", "changed_task", "changed_deep")
        )
        assert 0 <= int(b["peak_frame"]) < int(b["frames"]) and 0 <= int(b["peak_joint"]) < 22
        assert float(b["input_max_mm"]) >= 0 and float(b["absolute_mesh_min_delta_cm"]) >= 0
        assert 0 <= float(b["mean_mm"]) <= float(b["output_max_mm"]) < 3000
    print(
        "Frozen replay, max joint error vs same-controller archive, mm:",
        max(float(t["output_max_mm"]) for t in matched),
    )
    print("Full floor core", len(z), "including 2400 calls in the history table. Reskinned", len(details))
    return z


def check_contact(root):
    page = (root / "contact.html").read_text(encoding="utf-8")
    assert not re.search(r"<(?:script|iframe|video|img)\b[^>]*\bsrc=", page, re.I)
    payload = re.search(r'id="payload">([A-Za-z0-9+/=]+)</script>', page).group(1)
    obj = json.loads(gzip.decompress(base64.b64decode(payload, validate=True)))
    core = {(r["arm"], int(r["idx"])): r for r in read(root / "floor_core.csv.gz")}
    rows = {(r["arm"], int(r["idx"])): r for r in read(root / "penetration.csv")}
    inputs = read(root / "input_state.csv")
    full = {(r["arm"], int(r["idx"])): r for r in inputs}
    assert len(inputs) == len(full) and set(full) == set(core)
    heights = {}
    for key, row in full.items():
        y = float(row["input_hand_cm"])
        assert math.isfinite(y) and int(row["history"]) > 0
        assert heights.setdefault(row["history"], y) == y
        assert int(row["input_deep"]) == int(y < -5.0)
        assert row["output_deep"] == core[key]["deep"]
        if key in rows:
            assert abs(float(rows[key]["input_hand_cm"]) - y) < 0.002
            assert rows[key]["inherited_hand"] == row["input_deep"]
    assert len(rows) == obj["records"] and obj["parents"] == PARENTS
    for v in obj["clips"]:
        assert v["arms"] and len(v["pose"]) == 15 and len(v["y"]) == 16
        assert all(len(p) == 69 and all(type(n) is int and abs(n) < 4000 for n in p) for p in v["pose"])
        assert all(abs(p[67] / 5 - y) <= 0.101 for p, y in zip(v["pose"], v["y"][1:], strict=True))
        for a in v["arms"]:
            k = a, v["idx"]
            rec = rows.pop(k)
            assert all(core[k][name] == v[name] for name in ["action", "group"])
            assert int(core[k]["task"]) == v["task"]
            assert abs(float(rec["input_hand_cm"]) - v["y"][0]) < 0.002
            assert abs(float(rec["hand_cm"]) - min(v["y"][1:])) < 0.002
            assert int(rec["hands_frames"]) == v["count"]
    assert not rows
    print("Contact onset:", len(obj["clips"]), "paired reviews covering", obj["records"], "failures")


def check_diagonal(root):
    html = (root / "diagonal.html").read_text(encoding="utf-8")
    assert not re.search(r"<(?:script|iframe|video|img)\b[^>]*\bsrc=", html, re.I)
    payload = re.search(r'id="payload">([A-Za-z0-9+/=]+)</script>', html).group(1)
    items = json.loads(gzip.decompress(base64.b64decode(payload, validate=True)))
    keyed = {(r["arm"], int(r["idx"])): r for r in read(root / "floor_core.csv.gz")}
    changed = {(a, k) for (a, k), r in keyed.items() if not int(r["same_as_C"])}
    table = {(r["arm"], int(r["idx"])): r for r in read(root / "diagonal.csv")}
    assert len(table) == 64 and len(items) == 32
    assert changed == {(a, p["idx"]) for p in items for a in ("R", "RT")}
    for it in items:
        assert it["n"] in (90, 180) and len(it["rows"]) == len(it["points"]) == 2
        for i, a in enumerate(("C", "RT")):
            row = it["rows"][i]
            k = a, it["idx"]
            assert row["arm"] == a and all(str(v) == table[k][f] for f, v in row.items())
            assert 0 <= row["peak_frame"] < it["n"]
            peer = "T" if a == "C" else "R"
            assert keyed[k]["action"] == "diagonal"
            assert keyed[k]["task"] == keyed[peer, it["idx"]]["task"] == str(row["task"])
            check_links(base64.b64decode(it["points"][i], validate=True), it["n"])
    print("Changed historical outputs available in pairs:", len(items))


def main():
    if not __debug__:
        raise RuntimeError("Use the default Python settings to verify the evidence.")
    root = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]).resolve()
    plan = check_index(root)
    check_parent_tables(root)
    records = checked_cases(root, plan)
    history = checked_history(root)
    history.extend(y for y in check_floor(root) if y["group"] != "primary")
    checked_timing(root)
    check_extra_study(root)
    check_contact(root)
    check_diagonal(root)
    page(root / "focus.html", 1120, records, plan)
    page(root / "controls.html", 960, records, plan)
    for x in ARM:
        total = [r for r in [*records.values(), *history] if r["arm"] == x]
        assert len(total) == 5192
        print(x, "Hard failures:", {k: sum(int(r[k]) for r in total) for k in HARD})
    print("Verified public evidence. Inspect the counts and review motion quality separately.")


if __name__ == "__main__":
    main()
