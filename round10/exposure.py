"""Replay all sampling decisions without a model or a GPU. Reflections are not new sources."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round7.learn import SEEDS
from .bank import root, verified
from .learn import PHASES, recipe
from .field import COUNTS, ObservedDraw
from .context import Intervals


def trace(seed, phase, rows, std):
    p = root()/phase/str(seed)
    args = load_json(p/"settings.json")
    doc = load_json(p/"verified.json")
    _, _, saves, lr, offset, _, _ = PHASES[phase]
    check(all(doc[k] == v for k, v in args.items()) and doc["seed"] == seed and doc["steps"] == max(saves)
          and doc["log"] == sha256(p/"updates.jsonl") and doc["code"] == recipe() and doc["lr"] == lr
          and doc["corpus"]["batch"] == COUNTS and doc["batch"] == sum(COUNTS.values())
          and doc["corpus"]["corrected"] == sha256(root()/"wrists/manifest.json")
          and doc["corpus"]["bank"] == sha256(root()/"bank.json"), "wrong training record")
    data = [v[0] for v in rows]
    mask = np.array([v[2] for v in rows]).astype(bool)
    mask[:, [0, 3]] = False
    indices = [i for i, r in enumerate(data) if r["origin"] not in ("paired", "diverse") and mask[i].any()]
    features = (np.repeat(mask, 6, axis=1) & (std[None] >= .001)).sum(1)
    sampler = ObservedDraw(data, seed+offset, indices)
    if phase == "core":
        sampler = Intervals(sampler)
    draws, frames, tally, seen = Counter(), Counter(), Counter(), set()
    by_id, by_actor = defaultdict(Counter), defaultdict(Counter)
    stats = []
    step = 0
    with (p/"updates.jsonl").open() as file:
        for step, line in enumerate(file, 1):
            row = json.loads(line)
            values = (row["loss"], row["grad"], row["lr"])
            check(step == row["step"] and np.isfinite(values).all() and min(values)>0., "update error")
            stats.append(values)
            batch = sampler.select()
            check([list(map(int, x)) for x in batch] == row["draw"], "non-reproducible draw")
            groups, actors = set(), set()
            for i, start, length in batch:
                r = data[i]
                key = (r["key"] or "context").split("_")[0]
                owner = (key, r["actor"])
                a, b = r["core"]
                check(0 <= start < start+length <= r["frames"] and features[i] > 0
                      and r["group"] not in groups and owner not in actors
                      and (a <= start and start+length <= b or
                           phase == "window" and start <= a and start+length >= b), "invalid exposure")
                seen.add(r["index"])
                groups.add(r["group"])
                actors.add(owner)
                name = r["origin"]+"/"+str(r["key"])
                draws[name] += 1
                frames[name] += int(length)
                tally[key] += int(features[i]*length)
                by_id[key][r["id"]] += 1
                by_actor[key][r["actor"]] += 1
    check(step == doc["steps"] and len(seen) == doc["observed"] and draws == doc["draws"]
          and frames == doc["frames"] and sum(draws.values()) == step*doc["batch"]
          and seen == {data[i]["index"] for i in indices}, "exposure drift")
    paired = {}
    for k,h in by_id.items():
        a = by_actor[k]
        n = sum(h.values())
        paired[k] = dict(n=n, actors=len(a), sources=len(h), high=max(h.values()),
                         max_share=max(h.values())/n, actor_share=max(a.values())/n,
                         observed_features=tally[k])
    return dict(updates=step, examples=sum(draws.values()), frames=sum(frames.values()),
                retained=len(seen), types=paired, features=sum(tally.values()), log=doc["log"],
                min_med_max=np.percentile(stats, [0,50,100], axis=0).tolist())


def audit(verify):
    rows, _, _, meta = verified()
    path = Path(os.environ["HYROOT"])/"stats"
    check([sha256(path/f) for f in ("Mean.npy","Std.npy")] == meta["stats"], "normalization identity")
    std = np.load(path/"Std.npy", allow_pickle=False).reshape(-1)[75:135].astype(np.float32)
    docs = {}
    for seed in SEEDS:
        for phase in PHASES:
            result = trace(seed, phase, rows, std)
            docs[phase+"_"+str(seed)] = result
            print("EXPOSURE", phase, seed, result["examples"], result["retained"], result["types"]["wave"], flush=True)
    entry = dict(source=sha256(Path(__file__)), bank=sha256(root()/"bank.json"), records=docs)
    file = root()/"exposure.json"
    if not verify and not file.exists():
        write(file, entry)
    check(load_json(file) == entry, "audit changed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    audit(p.parse_args().verify)
