"""Paired measurement of all frozen schedules, with separate physical failure counts."""

from paired import *
from pathlib import Path


def summarize_legacy():
    allsets = {}
    bench = []
    probes = []
    for arm in arms:
        root = D / "regression" / arm
        certs = sorted(root.glob("*/complete.json"))
        assert certs
        captures = []
        for p in certs:
            a = json.loads(p.read_text())
            assert a["arm"] == arm and a["launches"] == 16
            if a["kind"] == "all":
                captures.append(p.parent)
            f = p.parent / "timing.jsonl"
            hello = p.parent / "hello.json"
            assert a["timing"] == h(f) and a["startup"] == h(hello)
            start = json.loads(hello.read_text())
            delta = max(
                z.get("merged_vs_compiled", z.get("unmerged_vs_compiled"))["max_mm"]
                for z in start["probes"]
            )
            assert start["profile_launches"] == 16 and len(start["probes"]) == 7 and delta < 1
            probes.append(
                dict(
                    arm=arm,
                    session=p.parent.name,
                    kind=a["kind"],
                    gpu=start["device"],
                    startup_wall_s=round(start["startup_wall_s"], 3),
                    memory_gib=round(start["memory_gib"], 3),
                    max_mm=round(delta, 7),
                    launches=16,
                )
            )
            entries = [json.loads(s) for s in f.read_text().splitlines()]
            assert len(entries) == 192
            assert sum(z["group"] == "stock" for z in entries) == 160
            for j, z in enumerate(entries):
                assert z["hash"] == entries[j ^ 1]["hash"] and z["hot"] == j % 2
                assert z["slots"] == 200 and z["launches"] == 16 and z["arm"] == arm
                bench.append(dict(session=p.parent.name, kind=a["kind"], **z))
        assert len(captures) == 1
        records = read(root / "legacy.csv")
        assert len(records) == 2536
        allsets[arm] = data = {x["case"]: x for x in records}
        assert len(data) == len(records)
        last = None
        for y in records:
            z = root / "motions" / (y["case"] + ".npz")
            assert h(z) == y["sha256"]
            if int(y["turn"]) != 1:
                assert last and last["chain"] == y["chain"] and int(last["turn"]) + 1 == int(y["turn"])
                assert last["out"] == y["source"]
            last = y
    keys = list(allsets["C"])
    assert all(list(d) == keys for d in allsets.values())
    for k in keys:
        baseline = allsets["C"][k]
        for d in allsets.values():
            r = d[k]
            for z in ("action", "phase", "frames", "group", "turn", "seed", "chain"):
                assert r[z] == baseline[z]
            if int(r["turn"]) == 1:
                assert r["source"] == baseline["source"]

    def hit(rows, name):
        valid = [int(y[name]) for y in rows if y[name] != ""]
        return sum(valid), len(valid)

    summary = []
    for arm, cases in allsets.items():
        for g, ph in [("all", "all"), ("standing", "all"), ("natural", "all"), ("floor", "all")] + sorted(
            {(v["group"], v["phase"]) for v in cases.values()}
        ):
            vals = [
                y
                for y in cases.values()
                if g == "all" or (y["group"] == g and (ph == "all" or y["phase"] == ph))
            ]
            ok, n = hit(vals, "task")
            complete, n_full = hit(vals, "complete")
            diffs = [
                int(y["task"]) - int(allsets["C"][y["case"]]["task"]) for y in vals if y["task"] != ""
            ]
            summary.append(
                dict(
                    arm=arm,
                    group=g,
                    phase=ph,
                    count=len(vals),
                    hits=ok,
                    scored=n,
                    gain=diffs.count(1),
                    loss=diffs.count(-1),
                    structure=hit(vals, "structure")[0],
                    extra_hits=complete,
                    extra_scored=n_full,
                    **{k: hit(vals, k)[0] for k in ("seam_fail", "deep", "shoulder_fail")},
                    shoulder_peak=max(float(y["shoulder_deg_s"]) for y in vals),
                    mesh_cm=min(float(y["min_cm"]) for y in vals),
                    seam_peak=max(float(y["seam_deg_s"]) for y in vals),
                    identical=sum(y["motion"] == allsets["C"][y["case"]]["motion"] for y in vals)
                )
            )
    csvout("legacy_summary.csv", summary)
    csvout("legacy_all.csv", [v for c in allsets.values() for v in c.values()])
    csvout("timing.csv", bench)
    csvout("startup.csv", probes)
    timing = []
    for arm in arms:
        for group in ["stock", "focus"]:
            for n in [0, 90, 180]:
                for hot in (0, 1):
                    measures = [
                        b
                        for b in bench
                        if b["arm"] == arm
                        and b["group"] == group
                        and b["hot"] == hot
                        and n in (0, b["frames"])
                    ]
                    values = [b["ms"] for b in measures]
                    p50, p95, p100 = np.percentile(values, [50, 95, 100])
                    timing.append(
                        dict(
                            arm=arm,
                            group=group,
                            seconds=n // 30,
                            hot=hot,
                            n=len(measures),
                            p50=round(float(p50), 3),
                            p95=round(float(p95), 3),
                            max_ms=round(float(p100), 3),
                            worker50=round(float(np.median([b["worker_ms"] for b in measures])), 3),
                        )
                    )
    csvout("latency.csv", timing)
    for r in summary:
        if r["phase"] == "all":
            print(
                *[
                    r[k]
                    for k in "arm group hits scored gain loss structure seam_fail deep shoulder_fail shoulder_peak".split()
                ]
            )
    for r in timing:
        if r["seconds"] == 0:
            print(*[r[k] for k in "arm group hot n p50 p95".split()])


if __name__ == "__main__":
    summarize_legacy()
