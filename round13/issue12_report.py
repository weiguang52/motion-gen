"""Pack public diagnostics. No original histories, weights, filesystem paths or requests."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json
from round13.issue12 import PROMPTS, EXTRA
from round13.issue12_metrics import assess

BASE = "c77c2a39f81efa7268caf18a783f95c94760f3d7"


def counts(rows):
    scored = [r for r in rows if r["proxy"] is not None]
    return dict(requests=len(rows), scored=len(scored), matched=sum(r["proxy"] for r in scored),
                misses=[r["case_id"] for r in scored if not r["proxy"]],
                seam_pass=sum(r["seam"] for r in rows),
                deep=sum(r["body_min_cm"] < -5 for r in rows),
                overspeed=sum(r["shoulder_dps"] > 1000 for r in rows),
                technical=sum(r["safe"] for r in rows))


def matched(before, after):
    keys = ("case_id", "text", "n", "seed", "input")
    check(len(before) == len(after) and all(all(x[k] == y[k] for k in keys)
          for x, y in zip(before, after)), "different comparison cases")
    return dict(decisions_equal=sum(x["proxy"] == y["proxy"] for x, y in zip(before, after)),
                hashes_equal=sum(x["output"] == y["output"] for x, y in zip(before, after)))


def pack(path, single, seed):
    meta = load_json(path/"identity.json")
    check(meta["role"] == f"r13_{seed}" and meta["slots"] == 200, "wrong identity")
    bypass = single/"bypass"/str(seed)/"summary.json"
    stats = load_json(bypass)
    check(int(stats["seed"]) == seed and len(stats["results"]) == 160, "bypass coverage")
    check(all(v["equal"] and v["delta"] == 0 for v in stats["results"].values()), "bypass changed")
    row = {k: load_json(path/(k+"_audit.json")) for k in ("legacy", "natural", "timing", "special", "stress")}
    check(len(row["special"]) == 64 and len(row["stress"]) == 72, "incomplete diagnostics")
    row["control"] = {k: meta[k] for k in ("role", "adapter", "controller", "slots", "training_steps")}
    row["no_prefix"] = {k: stats[k] for k in ("n", "equal", "semantic", "delta")}
    row["no_prefix"]["audit_sha256"] = sha256(bypass)
    row["totals"] = {g: counts(row[g]) for g in ("special", "stress")}
    row["timing_sha256"] = sha256(path/"timing.jsonl")
    return row


def repeat_metrics(source, folder, rows):
    # The hashes cover the final 20 frames. Quantify floating-point drift in
    # exported joints as well, across the whole generated continuation.
    repeat = assess(folder)
    agreement = matched(rows, repeat)
    delta = 0.
    for row in rows:
        filename = Path("motions")/(row["case_id"]+".npz")
        with np.load(source/filename) as x, np.load(folder/filename) as y:
            check(np.array_equal(x["past"], y["past"]), "different input motion")
            delta = max(delta, float(np.abs(x["joints"]-y["joints"]).max()))
    agreement["max_abs_joint_delta_mm"] = 1000*delta
    return dict(repeat=counts(repeat), repeat_agreement=agreement)


def paired_times(frozen, candidate):
    samples = [[json.loads(line) for line in (folder/"timing.jsonl").read_text().splitlines()]
               for folder in (frozen, candidate)]
    check(all(len(rows) == 160 for rows in samples), "timing coverage")
    diff = []
    for i, (x, y) in enumerate(zip(*samples)):
        check(all(x[k] == y[k] for k in ("seed", "frames", "hit")), "unpaired traffic")
        for row in (x, y):
            meta = row["meta"]
            check(not meta["response_cache"] and bool(i % 2) == row["hit"] == meta["text_cache_hit"]
                  and meta["model_forward_calls"] == meta["graph_replays"] == meta["sampling_steps"] == 16,
                  "cache or graph mismatch")
        if x["hit"]:
            diff.append(y["ms"]-x["ms"])
    return dict(n=len(diff), median_delta_ms=float(np.median(diff)),
                hit_pairs_ms=[[x["ms"], y["ms"]] for x, y in zip(*samples) if x["hit"]])


def report(args):
    sides = {k: pack(folder, single, seed) for k, folder, single, seed in (
        ("A", args.a, args.single_a, 20261213), ("B", args.b, args.single_b, 20261214))}
    matched(sides["A"]["special"], sides["B"]["special"])
    matched(sides["A"]["stress"], sides["B"]["stress"])
    old = assess(args.reference)
    matched(old, sides["A"]["special"])
    trials = {}
    for role, folder, rows in (("frozen", args.frozen, old), ("candidate", args.candidate, sides["A"]["special"])):
        info = load_json(folder/"summary.json")
        check(info["code"] == role and info["source"] == sha256(folder/"timing.jsonl"), "timing drift")
        ident = info["identity"]
        check(ident["slots"] == 200 and ident["adapter"] == sides["A"]["control"]["adapter"], "different weight")
        if role == "frozen":
            for name, expected in ident["controller"].items():
                data = subprocess.check_output(["git", "show", BASE+":round13/"+name+".py"])
                check(hashlib.sha256(data).hexdigest() == expected, "different frozen code")
            reference = args.reference/"identity.json"
            if reference.exists():
                check(load_json(reference)["controller"] == ident["controller"], "different primary control")
        else:
            check(ident["controller"] == sides["A"]["control"]["controller"], "different candidate code")
        source = args.reference if role == "frozen" else args.a/"special"
        trials[role] = dict(stats=info["stats"], timing_sha256=info["source"], **repeat_metrics(source, folder, rows))
    reverse = {}
    if args.reverse:
        for role, folder, original, source, rows in (
            ("frozen", args.reverse[0], args.frozen, args.reference, old),
            ("candidate", args.reverse[1], args.candidate, args.a/"special", sides["A"]["special"]),
        ):
            info = load_json(folder/"summary.json")
            check(info["code"] == role and info["source"] == sha256(folder/"timing.jsonl"), "reverse timing")
            check(info["identity"] == load_json(original/"summary.json")["identity"], "different reverse worker")
            reverse[role] = dict(stats=info["stats"], timing_sha256=info["source"], **repeat_metrics(source, folder, rows))
        reverse["paired_hot"] = paired_times(*args.reverse)
    wording = load_json(args.candidate/"wording"/"pairs.json")
    check(len(wording) == 36, "wording coverage")
    for cid, (x, y) in wording.items():
        check(all(x[k] == y[k] for k in ("history", "n", "seed", "action")) and x["n"] == 90 and
              x["text"] == PROMPTS[x["action"]] and y["text"] == EXTRA[x["action"]], "unexpected pair "+cid)
    videos = {}
    for group, prompts in (("primary", PROMPTS), ("stress", EXTRA)):
        for key in prompts:
            name = group+"/"+key+".mp4"
            p = args.videos/name
            videos[name] = dict(bytes=p.stat().st_size, sha256=sha256(p))
    return dict(schema="issue12.v1", baseline=BASE,
                fps=30, history=20, special_frames=90, stress_frames=[75, 180],
                percentiles=dict(timing=["p50_ms", "p95_ms", "max_ms"], matched_timing=["p50_ms", "p95_ms"],
                                 stance=["p50", "p95", "max"],
                                 stance_order=["old_roll_deg", "old_ankle_cm", "new_roll_deg", "new_ankle_cm"]),
                frozen_A=dict(totals=counts(old), special=old), arms=sides,
                matched_timing=trials, paired_hot=paired_times(args.frozen, args.candidate),
                reverse_timing=reverse, wording_A=wording, videos=videos)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for key in ("reference", "a", "b", "frozen", "candidate", "single_a", "single_b", "videos", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--reverse", nargs=2, metavar=("FROZEN", "CANDIDATE"), type=Path)
    args = cli.parse_args()
    payload = report(args)
    text = json.dumps(payload, allow_nan=False, separators=(",", ":"), default=lambda x: x.item())
    with args.output.open("x") as out:
        out.write(text+"\n")
    print("PUBLIC_REPORT", len(payload["videos"]), len(text))
