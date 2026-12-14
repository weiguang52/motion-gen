"""Reconstruct every history from source or predecessor bytes, then score both skeletons."""
import argparse
from collections import Counter
import json

import numpy as np

from round1.codec import check, decode201, read_npz, sha256
from round3.protocol import load_json
from round5.clean import digest
from round5.rig import rebase
from round9.bridge import fingerprint
from round12.audit import motion
from round12.histories import read, rigs
from round12.metrics import evaluate, chain_turn
from round12.plan import load
from .client import labels as parse, check_route, recipe
from .paths import ROLES, root, code, record, folder, prior, BASELINE, PARENT_RELEASE


def identity_for(role):
    check(role in ROLES and sha256(prior()/"release.sha256")==PARENT_RELEASE, "unknown setup")
    old = role.replace("r13_", "r11_")
    earlier = load_json(prior()/"http"/old/"identity.json")
    check(earlier["slots"]==200 and earlier["training_steps"]==0 and earlier["role"]==old and
          earlier["plan"]==sha256(prior()/"plan.json"), "unrelated baseline")
    return dict(earlier, parent=old, role=role, research=BASELINE,
                entry=code("entry")["entry"], controller=recipe())


def verified(role, phase="http"):
    out = folder(role, phase)
    info = load_json(out/"complete.json")
    result = load_json(out/"responses.json")
    check(result["identity"] == load_json(out/"identity.json") == identity_for(role),
          "different code, weights or inputs")
    for key in ("identity", "responses", "startup", "timing"):
        check(info[key]==sha256(out/(key+(".jsonl" if key=="timing" else ".json"))), "unbound replay")
    return out, result


def verify_flow(z, expected, r, m, role, rig, display, identity, prev_id):
    x = z["native"]
    check(np.array_equal(z["rest"], display) and x.shape == (r["n"], 201)
          and np.isfinite(x).all() and np.array_equal(z["history"], expected)
          and m["input"] == fingerprint(expected) and m["prev"] == prev_id,
          "not the exact previous output")
    check(np.array_equal(z["past"], rebase(expected, rig, display)[0]), "wrong display history")
    labels = parse(r["text"], expected, rig)
    check(labels == m["route"], "different parse")
    check_route(m["meta"], r, labels, identity)
    c = decode201(x, display)
    err = np.abs(c["joints"]-z["joints"]).max()
    check(err < 1.e-4 and abs(err*1000.-m["fk_mm"]) < 1.e-6, "serialized FK")
    normed, _ = rebase(x, display, rig)
    check(fingerprint(normed[-20:]) == m["output"], "wrong tail")
    return normed, c["pose_mats"]


def timing(role, restart, identity, plan):
    out = folder(role, "restart" if restart else "http")
    complete = load_json(out/"complete.json")
    check(complete["identity"] == sha256(out/"identity.json") and identity == load_json(out/"identity.json")
          and complete["timing"] == sha256(out/"timing.jsonl") and
          complete["startup"] == sha256(out/"startup.json") and complete["traffic"] == digest(plan)
          and complete["responses"] == sha256(out/"responses.json"), "stale measurement")
    hello = load_json(out/"startup.json")
    check(hello["profile_launches"] == 16 and "4090" in hello["device"] and hello["fps"] == 30,
          "benchmark identity")
    probes = [p.get("merged_vs_compiled", p.get("unmerged_vs_compiled"))["max_mm"] for p in hello["probes"]]
    check(len(probes) == 7 and max(probes) < 20., "parity guard")
    data = [json.loads(line) for line in (out/"timing.jsonl").read_text().splitlines()]
    check(len(data) == 2*len(plan) == 160, "timing size")
    for i, x in enumerate(data):
        pair, row = data[i ^ 1], plan[i//2]
        info = x["meta"]
        check(x["hit"] == info["text_cache_hit"] == bool(i % 2) and not info["response_cache"] and
              info["history_origin"] and info["adapter"] == identity["adapter"] and
              info["guidance_scale"] == 5 and info["dtype"] == "fp32" and
              info["model_forward_calls"] == info["graph_replays"] == info["sampling_steps"] == 16 and
              x["frames"] == row["num_frames"] and x["seed"] == row["seed"] and
              x["motion_hash"] == pair["motion_hash"] and 0. < x["ms"] < 120000., "invalid pair")
    stats = {}
    for n in (0, 90, 180):
        for hit in (False, True):
            v = [x["ms"] for x in data if x["hit"] == hit and (not n or x["frames"] == n)]
            check(len(v) == (40 if n else 80), "incomplete timing cell")
            stats[str(n)+("_hot" if hit else "_cold")] = np.percentile(v, [50, 95]).tolist()
    return (dict(stats=stats, boot_s=hello["startup_wall_s"], parity_mm=max(probes),
                 binding=sha256(out/"complete.json")), [x["motion_hash"] for x in data[::2]])


def assess(role, verify):
    plan = load()
    _, data = read()
    rig, display = rigs()
    out, d = verified(role)
    identity = d["identity"]
    check(load_json(out/"complete.json")["plan"]==digest(plan["rows"]), "protocol drift")
    initial, h = timing(role, False, identity, plan["traffic"])
    indices = d["rows"]
    check(set(indices) == {r["case_id"] for r in plan["rows"]}, "response coverage")
    scores, angles = {}, {}
    expected = prev = None
    for i, r in enumerate(plan["rows"]):
        cid, chain = r["case_id"], r["chain"]
        if r["turn"] == 1:
            expected, prev = data[r["prefix"]], None
            orient = [decode201(expected, rig)["pose_mats"][-1:]]
        else:
            check(prev == chain+"-"+str(r["turn"]-1), "mismatched previous leg")
        m = indices[cid]
        z = motion(out, cid, m)
        norm, mats = verify_flow(z, expected, r, m, role, rig, display, identity, prev)
        a = evaluate(np.concatenate((z["past"], z["native"])), display, r)
        b = evaluate(np.concatenate((expected, norm)), rig, r, False)
        orient.append(mats)
        angles[chain] = chain_turn(orient)
        check(abs(a["seam_max_m"]-m["meta"]["seam_max_m"]) < 2.e-5 and
              abs(a["seam_root_m"]-m["meta"]["seam_root_m"]) < 2.e-5, "wrong seam")
        scores[cid] = dict(native=a, study=b, **m["route"])
        expected, prev = norm[-20:].copy(), cid
        if (i+1) % 320 == 0:
            print("CHECKED", role, i+1, flush=True)
    print("SCORES", role, len(scores), len(angles), "links",
          sum(x["prev"] is not None for x in indices.values()))
    for group in ("single", "multi", "down", "seated", "up"):
        s = [scores[r["case_id"]]["native"] for r in plan["rows"] if r["phase"] == group]
        print(group, len(s), "entry", sum(x["entry"] for x in s), "posture", sum(x["posture"] for x in s),
              "task", dict(Counter(x["task"] for x in s)), "seam", sum(x["seam"] for x in s),
              "peak", round(max(x["shoulder"]["peak"] for x in s), 1))
    record(root()/("scores_"+role+".json"), dict(role=role, rows=scores, turns=angles,
           source=sha256(out/"complete.json"), time=initial, timings=digest(h),
           methods=code("audit")), verify)


def restart_check(verify):
    results = {}
    for role in ROLES:
        identity = identity_for(role)
        plan = load()["traffic"]
        before, h = timing(role, False, identity, plan)
        after, repeated = timing(role, True, identity, plan)
        equal = sum(x == y for x, y in zip(h, repeated))
        results[role] = dict(before=before, after=after, equal=equal,
                             first=digest(h), second=digest(repeated))
        print("RESTART", role, equal, "/ 80", before["stats"], after["stats"])
    record(root()/"restart.json", results, verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=(*ROLES, "restart"))
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.role == "restart":
        restart_check(args.verify)
    else:
        assess(args.role, args.verify)
