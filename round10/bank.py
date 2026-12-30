"""Training-only source inventory. No waveform scores survive into the minibatch."""
from collections import Counter
from pathlib import Path
import argparse
import re

import numpy as np

from round1.codec import check, sha256
from round3.compose import VERBS
from round3.protocol import PACK, load_json, write
from round5.clean import digest
from round7.bank import parts
from round7.data import links, root as seventh
from round8.data import records, root as eighth
from .bouts import spans
from .curation import arms, flag, runs
from .data import donors, validate
from .pool import names
from .sources import root

UNILATERAL = ("wave", "point")
OTHER = re.compile(r"\b(wav\w*|goodbye|greet\w*|point\w*|clap\w*|applau\w*|salut\w*)\b", re.I)


def reflect(x, m):
    order = [0, 2, 1, 3, 5, 4, 7, 6, 9, 8]
    # Interleaved first two columns of S R S, S = diag(-1,1,1).
    q = x.reshape(len(x), 10, 3, 2)[:, order].copy()
    q[:, :, 0] *= -1
    q[:, :, :, 0] *= -1
    return q.reshape(len(x), 60), m[order]


def legacy(x, m, key, rest):
    # No old point is re-labelled as a wave (or vice versa).
    if key is None or key.split("_")[0] not in (*UNILATERAL, "clap"):
        return 0, len(x)
    side = int(key.endswith("_r"))
    wrist, fore, _ = arms(x, m, rest)
    if key.startswith("wave"):
        arcs = list(spans(wrist[:, side], fore[:, side], False))
        if arcs:
            _, a, b, _ = max(arcs, key=lambda r: r[0])
            return a, b
    else:
        hits = flag(x, m, key, rest)
        if key.startswith("point"):
            u = wrist[:, side, 0]*(1-2*side)
            if len(runs(u > .265, 3)) != 1:
                return
            hits = [(a, b, t) for a, b, t in hits if b-a >= 22 and
                    t["travel"] >= .335 and t["jitter"] < .094]
        else:
            hits = [(a, b, t) for a, b, t in hits if .074 <= t["excursion"] <= .2 and
                    t["delta"] <= 22 and b-a >= 30]
        if hits:
            return max(hits, key=lambda h: h[1]-h[0])[:2]


def entries():
    rows, phrases, lang, meta = records()
    prior, held, _ = links()
    original = {r["id"]: r for r in prior["records"] if r["pool"] == "local"}
    for f in (seventh()/"supplement/manifest.json", eighth()/"delta/manifest.json"):
        original.update({r["id"]: r for r in load_json(f)["rows"]})
    check(len(rows) == 1075 and len(original) == 507, "R8 source coverage")
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    selected, removed = [], Counter()
    for sid, x, m, forms, family, k in rows:
        if family != "real":
            # No teacher replay of the target expressions.
            if k and k.split("_")[0] in (*UNILATERAL, "clap", "salute") or OTHER.search(forms[0]):
                removed["target_teacher"] += 1
                continue
            x = x*m.repeat(6)
            g = actor = sid
            a, b = 0, len(x)
        else:
            r = original[sid]
            g, actor = r["group"], r["actor"]
            if not actor or actor == "unknown":
                removed["unknown_actor"] += 1
                continue
            if k is None and OTHER.search(forms[0]):
                removed["ambiguous"] += 1
                continue
            hit = legacy(x, m, k, rest)
            if hit is None:
                removed["insufficient"] += 1
                continue
            a, b = hit
            if k and k.startswith("wave"):
                i, j = max(0, a-22), min(len(x), b+22)
                x, a, b = x[i:j], a-i, b-i
        selected.append((dict(id=sid, actor=actor, group=g, forms=forms, key=k,
                              origin="r8" if family == "real" else family, core=[a, b]), x, m))
    for row, x, m in donors():
        info = {k: row[k] for k in ("id", "actor", "group", "forms", "key", "origin")}
        selected.append((dict(info, core=row["local_core"]), x, m))
    result, used = [], set()
    for i, (r, x, m) in enumerate(selected):
        a, b = r["core"]
        check(not held.intersection((r["actor"], r["group"])) and 0 <= a < b <= len(x),
              "invalid source or interval")
        check(all(t in phrases for t in r["forms"]) and len(r["forms"]) == 2, "unknown caption")
        validate(x, m)
        if r["origin"] not in ("paired", "diverse"):
            check(r["group"] not in used, "duplicate local source")
            used.add(r["group"])
        spec = dict(r, index=i, frames=len(x), reflected=False)
        result.append((spec, x, m))
        if (r["key"] or "").split("_")[0] in UNILATERAL:
            key = r["key"][:-1]+("l" if r["key"].endswith("r") else "r")
            alt = dict(spec, key=key, reflected=True, forms=["A person "+v+"." for v in VERBS[key]])
            y, n = reflect(x, m)
            check(np.array_equal(n, parts(names(key))) and np.array_equal(reflect(y, n)[0], x),
                  "incorrect mirrored arm")
            validate(y, n)
            result.append((alt, y, n))
    return result, phrases, lang, meta, removed


def identity(bank, removed):
    idx = [r for r, x, m in bank]
    real = [r for r in idx if r["origin"] not in ("paired", "diverse") and not r["reflected"]]
    breakdown = {}
    for act in (*UNILATERAL, "clap", "salute", ""):
        sel = [r for r in real if (r["key"] or "").startswith(act)]
        breakdown[act or "all"] = dict(groups=len({r["group"] for r in sel}),
              actors=len({r["actor"] for r in sel}), frames=sum(r["frames"] for r in sel),
              counts=Counter(r["origin"] for r in sel))
    return dict(source=sha256(Path(__file__)), donors=sha256(root()/"donors/manifest.json"),
                teachers=sha256(seventh()/"teacher/manifest.json"), digest=digest(idx),
                breakdown=breakdown, held_overlap=0, dropped=removed, rows=idx)


def verified(create=False):
    rows, phrases, lang, meta, removed = entries()
    facts = identity(rows, removed)
    f = root()/"bank.json"
    if create:
        write(f, facts)
    check(load_json(f) == facts, "bank drift")
    return rows, phrases, lang, meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    rows = verified(p.parse_args().freeze)[0]
    for k, v in load_json(root()/"bank.json")["breakdown"].items():
        print(k, v)
    print("VIEWS", len(rows), Counter((r["origin"], r["key"]) for r, _, _ in rows))
