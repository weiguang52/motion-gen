"""Admit only the annotated arm(s). Audit grouping and retain one real take per source."""
from collections import Counter
from pathlib import Path

import numpy as np

from round1.codec import check, read_npz, sha256
from round3.protocol import load_json, PACK
from round5.clean import digest
from round7.bank import parts
from .sources import root
from .scan import ARMS, identity
from .curation import arms, runs
from .bouts import collect


# Pinned order for private track review. Drop loops, crossing, vertical lifts
# and brief plateaus. Point exclusions lack a distinct approach or steady aim.
ORDER = "9359beef93f44a572c4400f62c0513896b7753b2eea71aaa3cb3d5d0700903ab"
REJECT = {3083, 3258, 3935, 5952, 5992, 6031, 6032, 6200, 6268, 6321,
          5658, 5659, 5856, 5858, 5974, 6048, 6218, 6259}


def names(key):
    return ARMS if key == "clap" else [ARMS[int(key.endswith("_r"))]]


def refine(x, tag, src, rest):
    key = tag["key"]
    a, b = tag["core"]
    i, j = tag["segment"]
    obs = tag["quality"]
    if key.startswith("point"):
        wrists, _, _ = arms(x, parts(ARMS), rest)
        s = int(key.endswith("_r"))
        w = wrists[:, s]
        if src["db"] != "bo" or "360" in src["subset"]:
            return None
        # Require evidence of one lateral reach and a stable target.
        if b-a < 22 or obs["travel"] < .335 or obs["jitter"] > .094:
            return None
        u = w[i:j, 0]*(1-2*s)
        if u[:min(12, a-i+1)].mean() > obs["travel"]-.12:
            return None
        if len(runs(u > .265, 3)) != 1:
            return None
        merit = .004*min(130, b-a) + obs["travel"]-obs["jitter"]
    else:
        if b-a < 40 or not .074 <= obs["excursion"] <= .20 or obs["delta"] > 22:
            return None
        merit = .004*min(115, b-a)-obs["gap"]
    if not 58 <= j-i <= 240:
        return None
    return dict(tag, core=[a, b], segment=[i, j], quality=obs, merit=round(merit, 6))


def choose():
    d = root()
    discovered = load_json(d/"discovery.json")
    sub = d/"eligible"
    raw, audit = [load_json(sub/f) for f in ("inputs.json", "audit.json")]
    check(discovered["code"] == sha256(Path(__file__).with_name("curation.py"))
          and raw["code"] == identity() and discovered["audit"] == sha256(sub/"audit.json")
          and audit["source"] == sha256(sub/"inputs.json") and digest(audit["rows"]) == audit["digest"],
          "changed extraction")
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    check(digest([(r["group"], r["actor"]) for r in raw["rows"]]) == ORDER, "different review order")
    picks = [e for e in collect(raw["rows"]) if e["index"] not in REJECT]
    for tag in discovered["rows"]:
        i = tag["index"]
        src, fmt = raw["rows"][i], audit["rows"][i]
        if i in REJECT or src["db"] != "bo" or tag["key"].startswith("wave"):
            continue
        file = sub/("%05d.npz" % i)
        check(fmt["sha256"] == sha256(file) and src["group"] == tag["group"]
              and src["actor"] == tag["actor"], "mismatched candidate")
        item = read_npz(file)
        hit = refine(item["x"], tag, src, rest)
        if hit:
            picks.append(hit)
    # Prefer distinct actors. Mirrored training views never count as a new source.
    seen, used, out = set(), Counter(), []
    for t in sorted(picks, key=lambda r: (-r["merit"], r["index"])):
        act = t["key"].split("_")[0]
        g = (act, t["actor"])
        if t["group"] in seen or used[g] >= (1 if act == "clap" else 3):
            continue
        used[g] += 1
        seen.add(t["group"])
        out.append(t)
    return sorted(out, key=lambda v: v["index"])


def stats(selected):
    for k in ("wave", "point", "clap", ""):
        pool = [v for v in selected if v["key"].startswith(k)]
        print("SELECT", k or "all", len(pool), len({v["group"] for v in pool}),
              len({v["actor"] for v in pool}), sum(v["segment"][1]-v["segment"][0] for v in pool),
              Counter(v["key"] for v in pool), Counter(v["subset"] for v in pool), flush=True)


if __name__ == "__main__":
    stats(choose())
