"""Recompute the timing table from individual requests, then publish it offline."""
import argparse
import json
from pathlib import Path

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round4.baselines import PROTOCOL
from .clean import project, digest
from .loopback import BASE
from .sample import STEPS, verified


def distribution(seq):
    a = np.asarray(seq, dtype=float)
    check(len(a) and np.isfinite(a).all() and np.min(a) > 0, "invalid latency")
    return np.percentile(a, [50, 95]).tolist()


def offline(variant, delta):
    info = load_json(project()/(variant+"_latency.json"))
    records = info["logs"]
    check(info["protocol"] == PROTOCOL and info["adapter"] == delta and info["mode"] == variant
          and len(records) == 120, "wrong offline sample")
    result = []
    for length in (90, 180):
        cells, pairs = {}, []
        for tag, kind, key in (("base", "native", "base"), ("eager", "none", variant),
                               ("merged", "merged", "merged")):
            rr = [v for v in records if v["n"] == length and v["name"] == kind]
            cells[tag] = distribution([r["total"] for r in rr])
            check(cells[tag] == info["summary"][key+"_"+str(length)]["total"] and len(rr) == 20,
                  "wrong offline distribution")
            pairs.append([r["case"] for r in rr])
        check(pairs[0] == pairs[1] == pairs[2] and len(set(pairs[0])) == 20, "order mismatch")
        result.append(dict(mode=variant, n=length, **cells))
    merged = [r for r in records if r["name"] == "merged"]
    return result, dict(average_mm=float(np.mean([v["mean_mm"] for v in merged])),
                        max_mm=max(v["max_mm"] for v in merged))


def http(variant, delta, anchored=False):
    directory = project()/("anchored" if anchored else "http")/variant
    info = load_json(directory/"summary.json")
    wall = load_json(directory/"startup.json")
    plan = load_json(directory/"plan.json")
    check(info["timing"] == sha256(directory/"timing.jsonl") and info["startup"] ==
          sha256(directory/"startup.json") and info["base"] == BASE and info["variant"] == variant
          and info["plan"] == digest(plan) and len(plan) == 80, "wrong HTTP file")
    with (directory/"timing.jsonl").open() as f:
        logs = [json.loads(s) for s in f]
    check(len(logs) == 160, "wrong request count")
    for i, task in enumerate(plan):
        a, b = logs[2*i:2*i+2]
        check(not a["hit"] and b["hit"] and a["motion_hash"] == b["motion_hash"],
              "cache influenced geometry")
        for r in (a, b):
            m = r["meta"]
            check(m.get("history_origin", False) == anchored, "wrong height convention")
            check(m["model_forward_calls"] == 16 and r["seed"] == task["seed"]
                  and r["frames"] == task["num_frames"] and r["hit"] == m["text_cache_hit"]
                  and m["torch_compile"] and m["experimental_gpu_post"], "wrong runtime")
            if delta is not None:
                check(m["adapter"] == delta and m["merged_projections"] == 12 and
                      m["graph_replays"] == wall["profile_launches"] == 16, "wrong prefix graph")
            else:
                check(m["compile_metrics"]["profiled_cuda_graph_launches"] > 0, "no graph")
    result = []
    for n in (90, 180, 0):
        cells = {}
        for hit, key in ((False, "cold"), (True, "hot")):
            rows = [v for v in logs if v["hit"] == hit and (n == 0 or v["frames"] == n)]
            check(len(rows) == (40 if n else 80), "wrong timed group")
            cells[key] = distribution([r["ms"] for r in rows])
            check(cells[key] == info["stats"][str(n)+"_"+key]["latency_ms"], "changed timing summary")
        result.append(dict(mode=variant, n=n, start=wall["startup_wall_s"], **cells))
    detail = dict(timing_sha256=info["timing"], startup=wall, cases=info["plan"], source=info["base"],
                  launches=wall.get("profile_launches") or logs[0]["meta"]["compile_metrics"][
                      "profiled_cuda_graph_launches"])
    if anchored:
        record = load_json(directory/"serialized.json")
        check(record["protocol"] == PROTOCOL and record["variant"] == variant and
              record["stock_subset"] == 120 and len(record["sha256"]) == 600 and
              all(sha256(directory/"motions"/(k+".npz")) == v for k, v in record["sha256"].items()),
              "NPY audit changed")
        check(record["fk_max_mm"] < .1 and record["replay_delta_max_mm"] < 1.,
              "large drift on matched anchored probes")
        geometry = load_json(directory/"surface.json")
        check(geometry["serialized_sha256"] == sha256(directory/"serialized.json") and
              geometry["variant"] == variant and geometry["error_mm"] < .02 and
              geometry["stats"]["all"]["n"] == 600 and geometry["stats"]["history"]["n"] == 40,
              "wrong full mesh audit")
        detail["surface"] = {k: geometry[k] for k in ("stats", "vertices", "error_mm")}
        detail["check"] = {k: record[k] for k in ("stats", "fk_max_mm", "mesh_stats",
                           "stock_subset", "replay_delta_max_mm")}
    elif delta is not None:
        probe = load_json(directory/"export-check.json")
        check(probe["protocol"] == PROTOCOL and probe["variant"] == variant and probe["pilot_seed"] == 11
              and len(probe["hashes"]) == 120 and all(
                  sha256(directory/"post"/(k+".npz")) == v for k, v in probe["hashes"].items()),
              "export audit missing or changed")
        detail["check"] = {k: probe[k] for k in ("stats", "fk_max_mm", "abs_vertical_cm")}
        detail["boundary_cm"] = {key: np.percentile([v["meta"][key]*100 for v in logs[::2]],
                                   [50, 95, 100]).tolist() for key in ("seam_root_m", "seam_max_m")}
    return result, detail


def support_only(mode, delta):
    """Secondary matched timing. No change to original P50 samples or main scores."""
    logs = project()/(mode+"_latency.json")
    file = project()/(mode+"_residual.json")
    rec = load_json(file)
    cases = [(r["case"], r["n"]) for r in load_json(logs)["logs"] if r["name"] == "merged"]
    check(rec["protocol"] == PROTOCOL and rec["adapter"] == delta and rec["equal"] == 44
          and rec["max_abs"] == 0 and rec["calls"] == 44*16 and rec["order_source"] == sha256(logs)
          and len(rec["logs"]) == 80 and len(set(cases)) == 40, "residual capture drift")
    result = {}
    for tag in ("graph", "eager"):
        requests = [r for r in rec["logs"] if r["name"] == tag]
        check([(r["case"], r["n"]) for r in requests] == cases, "different graph traffic")
        for n in (0, 90, 180):
            key = tag+"_"+str(n)
            values = [r["total"] for r in requests if n == 0 or n == r["n"]]
            check(len(values) == (40 if n == 0 else 20), "bad group length")
            result[key] = distribution(values)
            check(result[key] == rec["summary"][key]["total"], "wrong residual total")
    return dict(latencies=result, equal=rec["equal"], max_abs=rec["max_abs"], calls=rec["calls"],
                capture_s=rec["capture_s"], sha256=sha256(file))


def additional():
    cross = load_json(project()/"cross_4k/report.json")
    fixed = load_json(project()/"fixed_gradient.json")
    train = load_json(project()/"training_audit.json")
    check(sha256(verified("r5_4k")[0]) == cross["adapter"] and len(cross["cases"]) == 140 and
          all(sha256(project()/"cross_4k"/f) == h for f, h in cross["files"].items()),
          "changed crossover inputs")
    check(fixed["order"] == train["order"] and fixed["updates"] == 0 and len(fixed["steps"]) == 14 and
          all(fixed["checkpoints"][k] == sha256(verified(k)[0]) for k in STEPS), "wrong checkpoints")
    return dict(cross=cross["summary"], reference_agree=cross["reference_agree"],
                gradients=fixed["summary"])


def run(dest):
    scores = load_json(dest/"summary.json")
    check(scores["protocol"] == PROTOCOL and (dest/"speed.js").read_text() == "window.SPEED=null;\n",
          "wrong destination or already published")
    output = dict(offline=[], http=[], overall=[], folding={}, details={}, support_only={},
                  anchored={}, **additional())
    for mode in ("base", *STEPS):
        delta = None
        if mode != "base":
            delta = sha256(verified(mode)[0])
            rows, output["folding"][mode] = offline(mode, delta)
            output["support_only"][mode] = support_only(mode, delta)
            output["offline"].extend(rows)
        data, detail = http(mode, delta)
        output["http"].extend(data[:2])
        output["overall"].append(data[-1])
        output["details"][mode] = detail
        if delta is not None:
            data, post = http(mode, delta, anchored=True)
            check(post["cases"] == detail["cases"], "different anchored traffic")
            output["anchored"][mode] = dict(time=data, detail=post)
    check(len({v["cases"] for v in output["details"].values()}) == 1, "different traffic")
    height = dest/"height"
    output["examples"] = load_json(height/"clips.json")
    check(len(output["examples"]) == 12 and all(sha256(height/r["filename"]) == r["sha256"]
          for r in output["examples"]), "missing comparison video")
    write(dest/"speed.json", output)
    script = "window.SPEED="+json.dumps(output, allow_nan=False)+";\n"
    (dest/"speed.js").write_text(script, encoding="utf8")
    print("TIMING_CHECK", output["overall"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    run(p.parse_args().destination)
