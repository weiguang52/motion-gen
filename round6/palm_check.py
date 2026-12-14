"""Isolated optional wrist projection. Frozen raw replay plus new end-to-end HTTP."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

from round1.codec import check, sha256
from round3.intent import EXPRESS, QUIET
from round3.protocol import load_json, write
from round4.baselines import datasets, PROTOCOL
from round4.evidence import score
from round5.clean import project
from round5.loopback import BASE, benchmark, cases, verify_archive
from .config import output, SEEDS, code_id
from .decision import criteria, evidence, decide
from .evaluate import cohort, motions
from .loopback import replay
from .palm import window
from .plane import Plane, geometry


def source_id():
    return code_id("palm", "palm_check", "probe", "phase_entry", "loopback", "graph", "stages")


@torch.inference_mode()
def replay_raw(seed):
    # The new part is a deterministic, leaf-joint-only function of the already
    # sampled latent and history. Reuse the exact 16-step proposals.
    torch.set_num_threads(1)
    plane = Plane(*geometry())
    d = output()/str(seed)
    dest = d/"palm"
    dest.mkdir(exist_ok=True)
    sets, past = datasets()
    data = load_json(d/"scores.json")
    raw = load_json(d/"offline.json")
    for tag, rows in sets.items():
        for row, x, _ in motions(seed, tag, rows):
            kind = row["condition"]
            if kind not in ("express","hold"):
                continue
            obs = past[row["prefix_id"]]
            prev = torch.tensor(x[None,19:20])
            seq = torch.tensor(x[None,20:])
            flag = torch.tensor([EXPRESS if kind=="express" else QUIET])
            after = window(seq, prev, flag, plane, torch.tensor([seq.size(1)]))
            check(torch.equal(after[..., :123],seq[..., :123]) and
                  torch.equal(after[..., 135:],seq[..., 135:]),"non-wrist change")
            y = np.concatenate([x[:20], after[0].numpy()])
            data[tag][row["case_id"]] = score(y, row, obs["rest_joints"])
        raw[tag] = cohort(rows, data[tag])
        print("WRIST", seed, tag, raw[tag]["express"]["passed"], raw[tag]["express"]["over740"])
    write(dest/"raw.json", {k:data[k] for k in sets})
    write(dest/"offline.json", dict(**{k:raw[k] for k in (*sets,"crossover")},
          raw=sha256(dest/"raw.json"), source=source_id(), input=sha256(d/"scores.json")))


def run_http(seed):
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="1", "reserve GPU1")
    src = Path(os.environ["ORIG"])/"code"
    count = verify_archive(src)
    sys.path.insert(0, str(src))
    rows, past = cases()
    d = output()/str(seed)
    role = "r6_"+str(seed)
    out = d/"palm/anchored"/role
    prior = d/"http/anchored"/role
    out.mkdir(exist_ok=False, parents=True)
    check(rows==load_json(prior/"plan.json"),"different timing matrix")
    original = load_json(prior/"summary.json")
    write(out/"plan.json", rows)
    record = load_json(d/"verified.json")
    write(out/"identity.json", dict(adapter=record["sha256"], parent=record["parent"],code=source_id()))
    logs = benchmark(role,out,rows,past,src,True,entry=Path(__file__).with_name("phase_entry.py"),
                     scratch=output()/"tmp",replay=replay)
    stats = {}
    for key, item in original["stats"].items():
        n, tag = key.split("_")
        v = [x["ms"] for x in logs if x["hit"] == (tag=="hot") and (n=="0" or x["frames"]==int(n))]
        check(len(v) == item["n"], "incomplete timing")
        stats[key] = dict(n=len(v),latency_ms=np.percentile(v,[50,95]).tolist())
    write(out/"summary.json", dict(variant=role, base=BASE, files=count, plan=original["plan"],
          stats=stats, timing=sha256(out/"timing.jsonl"), startup=sha256(out/"startup.json")))
    print("END_TO_END", seed, stats["0_hot"], stats["0_cold"])


def audit(seed):
    role = "r6_"+str(seed)
    d = output()/str(seed)
    folder = d/"palm/anchored"/role
    main = d/"http/anchored"/role
    prior, _, previous, old = evidence(project()/"anchored/r5_4k",output()/"r5_hand.json","r5_4k")
    report, http, hand, surface = evidence(folder, d/"palm/hands.json", role)
    raw = load_json(d/"palm/offline.json")
    identity = load_json(folder/"identity.json")
    baseline = load_json(main/"serialized.json")
    check(identity["adapter"] == load_json(d/"verified.json")["sha256"] and
          identity["code"] == raw["source"] == source_id() and raw["input"] == sha256(d/"scores.json")
          and raw["raw"] == sha256(d/"palm/raw.json") and baseline["protocol"]==PROTOCOL
          and prior["plan"] == report["plan"], "source mismatch")
    # Check all solver inputs. Pink uses the first 22 XYZ plus neck/head, not hand orientation.
    same = rises = 0
    max_diff = 0.
    table = load_json(folder/"serialized.json")
    for k, digest in baseline["sha256"].items():
        old_path = main/"motions"/(k+".npz")
        new_path = folder/"motions"/(k+".npz")
        check(sha256(old_path)==digest, "wrong source clip")
        with np.load(old_path, allow_pickle=False) as a, np.load(new_path, allow_pickle=False) as b:
            check(np.array_equal(a["rest"],b["rest"]),"different robot input")
            x, y = a["native"], b["native"]
            diff = float(np.abs(x[:,:123]-y[:,:123]).max())
            same += int(diff == 0.)
            max_diff = max(max_diff,diff)
            if table["mesh"][k]["task"] == "rise":
                rises += int(np.array_equal(x,y))
    tests = criteria(raw, http, report["stats"],prior["stats"],hand,previous,surface,old)
    tests["rise.unchanged"] = rises == 200
    tests["hand.hold"] = hand["hold"]["low"] <= previous["hold"]["low"]
    result = dict(seed=seed, passed=all(tests.values()),tests=tests,source=source_id(),
                  ik_identical=same,max_diff=max_diff,rises=rises)
    path = d/"palm/decision.json"
    if path.exists():
        check(load_json(path)==result, "prior decision differs")
    else:
        write(path,result)
    print("PALM_RESULT", seed, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=SEEDS, type=int, required=True)
    parser.add_argument("mode", choices=("raw","http","audit"))
    args = parser.parse_args()
    check(decide(args.seed)["passed"],"main gate failed")
    if args.mode == "raw":
        replay_raw(args.seed)
    elif args.mode == "http":
        run_http(args.seed)
    else:
        raise SystemExit(0 if audit(args.seed)["passed"] else 2)
