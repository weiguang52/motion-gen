"""Count real, unreflected sources before/after filtering and actual R10 exposure."""
import argparse
from collections import Counter, defaultdict
import json
import re

import numpy as np

from round1.codec import check, sha256
from round3.protocol import PACK, load_json, write
from round7.data import root as seventh
from round8.data import records
from round9.data import load_delta
from round10.bank import verified
from round10.curation import arms
from round10.direction import angle_evidence
from round10.metrics import measure
from .paths import SEEDS, root, eighth, ninth, tenth, code


def item(info, x, m, forms, key, rest, core=None):
    a, b = core or (0, len(x))
    v = dict(key=key, group=info["group"], actor=info["actor"], n=len(x), core=b-a)
    if key.startswith("point_"):
        side = int(key.endswith("_r"))
        w = arms(x, m, rest)[0][:, side].copy()
        w[:, 0] *= 1-2*side
        up = any(re.search(r"\b(?:diagon\w*|upward\w*|up|above|overhead|high)\b", t, re.I) for t in forms)
        v.update(up=up, physical=angle_evidence(w)["reason"] == "hit")
    if key.startswith("wave_"):
        local = x.copy().reshape(len(x), 10, 6)
        local[:, m == 0] = [1., 0., 0., 1., 0., 0.]
        wave = measure(local.reshape(len(x), 60), rest, key)
        v.update(full=wave["full"], raised=wave["raised"], lateral=wave["lateral"])
    return v


def sources():
    original = {r["id"]: r for r in load_json(PACK/"round3.json")["records"] if r["pool"] == "local"}
    for d in (seventh()/"supplement", eighth()/"delta", ninth()/"short"):
        original.update({r["id"]: r for r in load_json(d/"manifest.json")["rows"]})
    ref = np.load(PACK/"rest.npy", allow_pickle=False)
    def collect(rows):
        return [item(original[s], x, m, forms, k, ref) for s, x, m, forms, origin, k in rows
                if origin == "real" and k and k.startswith(("wave_", "point_", "clap", "salute"))]
    eight = collect(records()[0])
    nine = eight+collect(load_delta())
    ten = []
    for r, x, m in verified()[0]:
        if not r["reflected"] and r["origin"] not in ("diverse", "paired") and str(r["key"]).startswith(
                ("wave_", "point_", "clap", "salute")):
            ten.append(item(r, x, m, r["forms"], r["key"], ref, r["core"]))
    return dict(r8=eight, r9=nine, r10=ten)


def aggregate(rows):
    table = {}
    for k in ("wave_l", "wave_r", "wave", "point_l", "point_r", "point", "clap", "salute"):
        data = [v for v in rows if v["key"].startswith(k)]
        if not data:
            continue
        def count(key):
            return sum(int(v.get(key, False)) for v in data)
        table[k] = dict(n=len(data), groups=len({v["group"] for v in data}),
                        actors=len({v["actor"] for v in data if v["actor"] not in (None,"","unknown")}),
                        uncoded=sum(v["actor"] in (None,"","unknown") for v in data),
                        text_up=count("up"), motion_up=count("physical"), full=count("full"),
                        seconds=round(sum(v["n"] for v in data)/30., 2),
                        length={str(n): sum(v["n"] >= n for v in data) for n in (75, 90, 180)},
                        core={str(n): sum(v["core"] >= n for v in data) for n in (75, 90, 180)},
                        median_frames=float(np.median([v["n"] for v in data])))
    return table


def exposure(bank, seed, phase):
    path = tenth()/phase/str(seed)/"updates.jsonl"
    truth = load_json(tenth()/"exposure.json")["records"][phase+"_"+str(seed)]
    check(sha256(path) == truth["log"], "wrong training log")
    originals = [v for v in bank if not v["reflected"]]
    check(all(0 <= v["index"] < len(originals) and originals[v["index"]]["id"] == v["id"]
              for v in bank), "invalid view mapping")
    lengths, owners, mirror = defaultdict(Counter), defaultdict(Counter), Counter()
    for line in path.read_text().splitlines():
        for i, start, n in json.loads(line)["draw"]:
            v = bank[i]
            k = v["key"] or "context"
            check(0 <= i < len(bank) and 0 <= start < start+n <= v["frames"], "invalid draw")
            lengths[k][n] += 1
            owners[k][v["group"]] += 1
            mirror[k] += int(v["reflected"])
    check(sum(sum(m.values()) for m in lengths.values()) == truth["examples"], "exposure mismatch")
    return {k: dict(n=sum(m.values()), full=sum(c for n,c in m.items() if n == 180),
                    short=sum(c for n,c in m.items() if n <= 75), reflected=mirror[k],
                    groups=len(owners[k]), high=max(owners[k].values()))
            for k,m in lengths.items()}


def run(verify):
    rows = load_json(tenth()/"bank.json")["rows"]
    tables = {role: aggregate(data) for role, data in sources().items()}
    by_phase = {f"{phase}_{s}": exposure(rows, s, phase) for phase in ("window", "core") for s in SEEDS}
    out = dict(sources=tables, draws=by_phase, logic=code("coverage"),
               exposure=sha256(tenth()/"exposure.json"), bank=sha256(tenth()/"bank.json"))
    target = root()/"coverage.json"
    check(verify == target.exists(), "existing coverage")
    if verify:
        check(out == load_json(target), "coverage changed")
    else:
        write(target, out)
    for r, t in tables.items():
        for k, v in t.items():
            print(r, k, v["n"], v["groups"], v["actors"], v["text_up"], v["motion_up"],
                  v["full"], list(v["length"].values()), list(v["core"].values()))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--verify", action="store_true")
    run(a.parse_args().verify)
