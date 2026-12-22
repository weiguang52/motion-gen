"""CPU audit of the isolated issue #12 HTTP responses, including all inherited chains."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from round1.codec import check, decode201, sha256
from round3.protocol import load_json
from round6.plane import rot
from round12.audit import motion
from round12.histories import read, rigs
from round12.ledger import join
from round12.metrics import chain_turn, evaluate, risk
from round12.plan import load
from round12.surface import summary
from round13.attitude import measure
from round13.audit import identity_for, verify_flow
from round13.body import Body
from round13.issue12 import design, natural, stress
from round13.issue12_metrics import assess


def save(file, obj):
    text = json.dumps(obj, allow_nan=False, indent=2, default=lambda x: x.item())+"\n"
    if file.exists():
        check(file.read_text() == text, "different audit")
    else:
        file.write_text(text)


def distribution(seq):
    return np.percentile(seq, [50, 95, 100]).tolist()


def benchmark(root, info):
    hello = load_json(root/"startup.json")
    check(hello["profile_launches"] == 16 and len(hello["probes"]) == 7, "startup")
    lines = [json.loads(line) for line in (root/"timing.jsonl").read_text().splitlines()]
    plan = load()["traffic"]
    check(len(lines) == 2*len(plan) == 160, "incomplete timing")
    for i, item in enumerate(lines):
        row = plan[i//2]
        meta = item["meta"]
        check(item["hit"] == meta["text_cache_hit"] == bool(i % 2) and not meta["response_cache"]
              and meta["history_origin"] and meta["adapter"] == info["adapter"]
              and meta["model_forward_calls"] == meta["graph_replays"] == meta["sampling_steps"] == 16
              and item["motion_hash"] == lines[i ^ 1]["motion_hash"]
              and item["frames"] == row["num_frames"] and item["seed"] == row["seed"], "timing drift")
    return {str(n)+suffix: distribution([x["ms"] for x in lines if x["hit"] == hot
                                        and (n == 0 or x["frames"] == n)])
            for n in (0, 90, 180) for suffix, hot in (("_hot", True), ("_cold", False))}


def surface(body, x, meta):
    t = torch.tensor(x[None], dtype=torch.float32)
    # All 24,256 vertices, same rig as the original mesh audit.
    low = body.low(body.world(rot(t)))[0]+t[0, :, 1:2]+body.rest[0, 1]
    values = torch.stack((low.amin(-1), low[:, 4:].amin(-1), low[:, :2].amin(-1), low[:, 2]), -1).numpy()
    mesh = summary(values[1:], values[0])
    check(abs(mesh["body_m"]-meta["future_mesh_min_m"]) < 2e-5, "surface/worker discrepancy")
    return mesh


def stance(z):
    j = z["joints"]
    feet = decode201(z["past"], z["rest"])["joints"][-1:, 7:9]
    drift = np.linalg.norm((j[:, 7:9]-feet)[..., [0, 2]], axis=-1)
    roll = measure(z["native"], z["rest"])[:, 0]
    return (float(abs(np.median(roll))), float(100*drift.max()))


def controls(root, info, group, body):
    role = info["role"]
    h14 = group == "natural"
    if h14:
        rows, origins = natural()
        old = Path(os.environ["K14"])/role
        ref = load_json(old/"scores.json")["chains"]
    else:
        rows, origins = load()["rows"], read()[1]
        old = Path(os.environ["R13_LOCK"])/"http"/role
        ref = load_json(old.parents[1]/"ledger.json")[role]["chains"]
    p = root/group
    doc = load_json(p/"responses.json")
    before = load_json(old/"responses.json")["rows"]
    check(doc["identity"] == info and list(doc["rows"]) == list(before) ==
          [r["case_id"] for r in rows], "changed order or identity")
    rig, display = rigs()
    stats, chains, items, angles, deltas = [], {}, [], [], []
    for row in rows:
        key, cid = row["case_id"], row["chain"]
        m = doc["rows"][key]
        z = motion(p, key, m)
        if row["turn"] == 1:
            expected, previous = origins[row["prefix"]], None
            angles = [decode201(expected, rig)["pose_mats"][-1:]]
            items = []
        check(m["route"] == before[key]["route"], "changed legacy routing")
        norm, mats = verify_flow(z, expected, row, m, role, rig, display, info, previous)
        x = np.concatenate((z["past"], z["native"]))
        a = evaluate(x, display, row)
        mesh = surface(body, x[19:], m["meta"])
        safe = not any(risk(a, mesh).values())
        rec = dict(chain=cid, phase=row["phase"], prefix=row["prefix"], form=row["form"], n=row["n"],
                   task=a["task"], structure=a["structure"], safe=safe, study_task=None,
                   near=mesh["near"], body_m=mesh["body_m"], seam=a["seam"],
                   shoulder=max(a["shoulder"]["join"], a["shoulder"]["peak"]))
        items.append(rec)
        stats.append(rec)
        angles.append(mats)
        expected, previous = norm[-20:], key
        if row["phase"] in ("single", "multi"):
            baseline = motion(old, key, before[key])
            deltas.append((*stance(baseline), *stance(z)))
        if row["phase"] in ("single", "up") or row["turn"] == 3:
            chain = join(items, chain_turn(angles))
            chain["grounded"] = all(v["near"] >= 12 for v in items[:2]) if row["phase"] == "up" else None
            chains[cid] = chain
    check(set(chains) == set(ref), "chain coverage")
    cycles = [c for c in chains.values() if c["label"] == "cycle"]
    check(len(cycles) == (16 if h14 else 256), "cycle count")
    def comparison(key):
        return dict(old=sum(ref[c["chain"]][key] is True for c in cycles),
                    new=sum(c[key] is True for c in cycles),
                    lost=[c["chain"] for c in cycles if ref[c["chain"]][key] and not c[key]],
                    gained=[c["chain"] for c in cycles if not ref[c["chain"]][key] and c[key]])
    result = dict(requests=len(stats), response_hash=sha256(p/"responses.json"),
                  prior_hash=sha256(old/"responses.json"), cycles=len(cycles), known=sum(c["known"] for c in cycles),
                  structure=comparison("structure"), technical=comparison("technical"), task=comparison("task"),
                  upper=len(deltas), stance=[distribution(x) for x in zip(*deltas)],
                  upper_safe=sum(c["technical"] for c in chains.values() if c["label"] != "cycle"),
                  upper_chains=len(chains)-len(cycles),
                  seam_pass=sum(s["seam"] for s in stats), deep=sum(s["body_m"] < -.05 for s in stats),
                  overspeed=sum(s["shoulder"] > 1000 for s in stats))
    if h14:
        result["grounded"] = comparison("grounded")
    save(root/(group+"_chains.json"), chains)
    return result


@torch.inference_mode()
def audit(root, groups):
    info = load_json(root/"identity.json")
    check(info == identity_for(info["role"]), "code or adapter drift")
    body = Body().eval()
    for group in groups:
        if group == "timing":
            data = benchmark(root, info)
        elif group in ("special", "stress"):
            rows = design() if group == "special" else stress()
            here = root/group
            doc = load_json(here/"responses.json")
            check(info == doc["identity"] and list(doc["rows"]) == [r["case_id"] for r in rows], "wrong design")
            rig, display = rigs()
            starts = natural()[1]
            data = assess(root, group)
            for r, record in zip(rows, data):
                key = r["case_id"]
                check(all(record[k] == v for k, v in r.items()), "prompt mismatch")
                m = doc["rows"][key]
                z = motion(here, key, m)
                verify_flow(z, starts[r["prefix"]], r, m, info["role"], rig, display, info, None)
                mesh = surface(body, np.concatenate((z["past"][-1:], z["native"])), m["meta"])
                record["deep_frames"] = mesh["body5"]
                check(record["direction"] == (0 if record["proxy"] is None else 3), "wrong support mode")
        else:
            data = controls(root, info, group, body)
        save(root/(group+"_audit.json"), data)
        if isinstance(data, list):
            print(group, len(data), "safe", sum(x["safe"] for x in data), "proxy",
                  sum(bool(x["proxy"]) for x in data), "of", sum(x["proxy"] is not None for x in data))
        else:
            print(group, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("groups", nargs="+", choices=["timing", "special", "stress", "natural", "legacy"])
    args = parser.parse_args()
    audit(args.directory, args.groups)
