"""Timing controls for issue 13. One process and ephemeral socket per launch."""
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

RUN = Path(os.environ["RUN"])
# All six orders. Each variant is first, second and third twice.
VARIANTS = ("C", "RT", "RT6")
ORDERS = list(itertools.permutations(VARIANTS))
ROOT = RUN / "latency"
TARGET = RUN / "evidence"
# This is a predeclared engineering reference for reading the paired medians,
# not an online SLO or a change to any physical gate.
MARGIN_PERCENT = 2.0

def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()

def store(file, data):
    with file.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)

def read(file):
    return json.loads(file.read_text())

def table(path, rows):
    with path.open("w", newline="", encoding="utf8") as f:
        out = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)

def bound(tag):
    src = Path(os.environ["RT6DIR" if tag == "RT6" else "RTDIR"])
    arm = "C" if tag == "C" else "RT"
    return src, arm

def one(tag, folder):
    src, arm = bound(tag)
    assert src == Path(os.environ["D"])
    sys.path.insert(0, str(src))
    import legacy
    assert legacy.D == src and legacy.COMPUTE == 200
    order = [(k, row) for k, row in enumerate(legacy.plan["traffic"])]
    for j, key in enumerate("P4 P5 L4 L5 CR CL DR DL SR SL P2 L2 BR BL HR HL".split()):
        order.append((key, dict(prefix="N01", text=legacy.prompts[key], num_frames=(90, 180)[j % 2],
                                 seed=legacy.seeds[0])))
    inputs = []
    for i, (k, row) in enumerate(order):
        name = row["prefix"]
        hist = legacy.starts["N01"] if name == "N01" else legacy.past[name]
        digest = hashlib.sha256(json.dumps(row, sort_keys=True).encode() +
                                hist.astype("<f4").tobytes()).hexdigest()
        inputs.append(dict(group="stock" if i < 80 else "focus", i=k, frames=row["num_frames"],
                           seed=row["seed"], input_sha256=digest))
    assert len(inputs) == len(set(x["input_sha256"] for x in inputs)) == 96
    store(folder / "schedule.json", inputs)
    with legacy.private(arm, folder) as conn:
        legacy.timing(conn, arm, folder)
    files = ["timing.jsonl", "hello.json", "schedule.json"]
    store(folder / "complete.json", dict(tag=tag, arm=arm, model=legacy.adapter,
            runtime=sha(src / "runtime.sha256"), files={k:sha(folder / k) for k in files}))

def collect():
    ROOT.mkdir(exist_ok=True)
    dirs = [bound(k)[0] for k in ("RT", "RT6")]
    config = dict(orders=[list(x) for x in ORDERS], script=sha(Path(__file__)), slots=200, steps=16,
                  requests=192, bootstrap_seed=61230, margin_percent=MARGIN_PERCENT,
                  runtime=[sha(d / "runtime.sha256") for d in dirs])
    if not (ROOT / "plan.json").exists():
        store(ROOT / "plan.json", config)
    assert read(ROOT / "plan.json") == config
    for b, order in enumerate(ORDERS):
        for j, tag in enumerate(order):
            src, _ = bound(tag)
            group = ROOT / f"{b:02}_{j}_{tag}"
            group.mkdir(exist_ok=True)
            if list(group.glob("*/complete.json")):
                continue
            dest = group / time.strftime("%Y%m%d_%H%M%S")
            dest.mkdir()
            env = dict(os.environ, D=str(src), TMPDIR=str(src / "tmp"), MPLCONFIGDIR=str(src/"tmp/mpl"))
            print("START", b, j, tag, time.strftime("%T"), flush=True)
            subprocess.run([sys.executable, "-Bu", str(Path(__file__).resolve()), "one",
                            tag, str(dest)], env=env, check=True)
            print("DONE", b, j, tag, time.strftime("%T"), flush=True)

def pairs(samples, tag, baseline, cohort, hot, frames=0):
    # Preserve both the launch pairing and the within-schedule request pairing.
    blocks = []
    for b in range(len(ORDERS)):
        def match(v):
            return [s for s in samples if s["block"] == b and s["variant"] == v and s["hot"] == hot
                    and s["group"] == cohort and (not frames or s["frames"] == frames)]
        a, c = match(tag), match(baseline)
        assert a and [x["input_sha256"] for x in a] == [x["input_sha256"] for x in c]
        assert len(a) == (80 if cohort == "stock" else 16) // (2 if frames else 1)
        blocks.append([(x["ms"], y["ms"]) for x, y in zip(a,c)])
    return np.asarray(blocks, dtype=float)

def interval(delta):
    """Empirical launch x request bootstrap, descriptive only."""
    assert delta.ndim == 2
    rng = np.random.default_rng(61230)
    b,n = delta.shape
    a = rng.integers(0, b, (4000, b, 1))
    i = rng.integers(0, n, (4000, 1, n))
    return np.percentile(np.median(delta[a, i], axis=(1,2)), [2.5, 97.5])

def stats(matrix):
    assert matrix.shape[-1] == 2 and np.isfinite(matrix).all() and matrix.min()>0
    x = matrix[...,0]
    y = matrix[...,1]
    delta = x - y
    med = np.median(delta)
    lo,hi = interval(delta)
    block = np.median(delta, axis=1)
    pct = 100*med/np.median(y)
    return dict(p50_ms=np.median(x), p95_ms=np.percentile(x,95),
                ref_p50_ms=np.median(y), ref_p95_ms=np.percentile(y,95),
                paired_ms=med, paired_pct=pct, paired_low_ms=lo, paired_high_ms=hi,
                best_block_ms=block.min(), worst_block_ms=block.max(),
                marginal_ms=np.median(x)-np.median(y))

def summarize():
    plan = read(ROOT/"plan.json")
    assert plan["orders"] == [list(x) for x in ORDERS]
    assert plan["script"] == sha(Path(__file__))
    assert plan["margin_percent"] == MARGIN_PERCENT
    schedule, model = None, None
    data, launches, stats_rows, paired_runs = [], [], [], []
    for b, order in enumerate(ORDERS):
        for j, tag in enumerate(order):
            src, arm = bound(tag)
            folder, = (ROOT / f"{b:02}_{j}_{tag}").glob("*/complete.json")
            record = read(folder)
            folder = folder.parent
            assert record["tag"] == tag and record["arm"] == arm and record["runtime"] == sha(src / "runtime.sha256")
            assert record["model"] == (model or record["model"])
            model = record["model"]
            for k,v in record["files"].items():
                assert sha(folder / k) == v
            refs = read(folder/"schedule.json")
            if schedule is None:
                schedule = refs
            assert schedule == refs and len(refs) == 96
            start = read(folder/"hello.json")
            assert len(start["probes"]) == 7 and start["profile_launches"] == 16
            peak = max(z.get("merged_vs_compiled",z.get("unmerged_vs_compiled"))["max_mm"]
                       for z in start["probes"])
            assert peak < 1
            launches.append(dict(block=b, position=j, variant=tag, session=folder.name, gpu=start["device"],
                memory_gib=round(start["memory_gib"],3), startup_s=round(start["startup_wall_s"],3),
                peak_mm=round(peak,7), graph_replays=start["profile_launches"],
                schedule_sha256=record["files"]["schedule.json"], transport_sha256=sha(src/"transport.py") if tag!="C" else "",
                worker_sha256=sha(src/"entry.py" if tag!="C" else Path(os.environ["M"])/"round13/entry.py")))
            t = [json.loads(s) for s in (folder/"timing.jsonl").read_text().splitlines()]
            assert len(t) == 192
            for i, r in enumerate(t):
                row = refs[i//2]
                assert all(r[k] == row[k] for k in ("group","i","frames","seed"))
                assert r["arm"] == arm and r["hash"] == t[i^1]["hash"]
                assert r["slots"] == 200 and r["launches"] == 16 and r["hot"] == i%2
                data.append(dict(block=b, position=j, variant=tag, request=i//2,
                                 input_sha256=row["input_sha256"], **{k:v for k,v in r.items() if k!="arm"}))
    for group in ("stock","focus"):
        for hot in (0,1):
            for tag, ref in (("RT6","RT"),("RT6","C"),("RT","C")):
                for n in (0,90,180):
                    a = pairs(data, tag, ref, group, hot, n)
                    score = stats(a)
                    stats_rows.append(dict(variant=tag, base=ref, group=group, hot=hot, frames=n,
                        pairs=a.size//2, **{k:round(float(x),5) for k,x in score.items()}))
                    for b, m in enumerate(a):
                        paired_runs.append(dict(variant=tag, base=ref, group=group, hot=hot, frames=n, block=b,
                            pairs=len(m), p50_ms=round(float(np.median(m[:,0])),5),
                            base_ms=round(float(np.median(m[:,1])),5),
                            paired_ms=round(float(np.median(m[:,0]-m[:,1])),5)))
                    if not n:
                        print(tag, ref, group, hot, {k:round(float(v),3) for k,v in score.items()})
    table(TARGET / "launches.csv", launches)
    table(TARGET / "timing.csv", data)
    table(TARGET / "latency.csv", stats_rows)
    table(TARGET / "latency_by_block.csv", paired_runs)
    assert len(launches)==18 and len(data)==3456 and len(stats_rows)==36
    changes = {}
    for tag in VARIANTS:
        sets = {}
        for r in data:
            if r["variant"] == tag:
                sets.setdefault(r["input_sha256"],set()).add(r["hash"])
        assert len(sets) == 96
        changes[tag] = sum(len(x)>1 for x in sets.values())
    print("Cross-start hash divergence by variant", changes)
    print("P50 flag at stated reference", [r for r in stats_rows if r["variant"]=="RT6"
          and r["frames"]==0 and r["paired_pct"] > MARGIN_PERCENT])

if __name__ == "__main__":
    if len(sys.argv) == 1:
        collect()
        summarize()
    elif sys.argv[1]=="one":
        one(sys.argv[2],Path(sys.argv[3]))
    elif sys.argv[1]=="summarize":
        summarize()
    else:
        raise SystemExit("unknown stage")
