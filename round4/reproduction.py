"""Case-level stability and matched contrasts. They do not alter the frozen decision."""
from collections import Counter, defaultdict
from itertools import combinations

from round1.codec import check
from .rules import paired


def grid(items):
    """Require 40 distinct observed histories and the same five noise seeds on every one."""
    chosen = [r for r in items if r["condition"] == "express"]
    check(len({r["case_id"] for r in chosen}) == len(chosen) == 200, "expression identifiers")
    histories = defaultdict(list)
    for r in chosen:
        check(r["prefix_id"] and r["future_frames"] in (90, 180), "invalid history")
        histories[r["prefix_id"]].append(r)
    seeds = {r["seed"] for r in chosen}
    check(len(seeds) == 5 and len(histories) == 40 and
          all({r["seed"] for r in subset} == seeds and
              len({(r["group"], r["action"]) for r in subset}) == 1
              for subset in histories.values()), "history or noise replication")
    groups = [r["group"] for r in chosen]
    check(sorted(Counter(groups).values()) == [25]*8, "wrong evaluation sources")
    return chosen, groups


def matched(a, b, groups):
    """a minus b, preserving the same prefix, request and sampling seed."""
    check(all(type(x) is bool for v in (a, b) for x in v), "non-boolean decision")
    diff = paired(a, b, groups, per_group=25)
    both = sum(x and y for x, y in zip(a, b))
    neither = len(a)-both-diff["gains"]-diff["losses"]
    check(both+diff["gains"] == sum(a) and both+diff["losses"] == sum(b),
          "impossible matched totals")
    return dict(**diff, both=both, neither=neither)


def stability(items, scores):
    rows, groups = grid(items)
    cols = ("primary", "90", "180", "explicit")
    panel = {k: {} for k in cols}
    sentence = {}
    order = ("base", "round3", "pilot", "extend", "repeat")
    check(set(scores) <= set(order) and len(scores) > 1, "unknown model")
    for model in order:
        if model not in scores:
            continue
        data = scores[model]
        for key in cols:
            values = []
            for r in rows:
                tag = key if key in ("primary", "explicit") else (
                    "primary" if r["future_frames"] == int(key) else "swap")
                values.append(data[tag][r["case_id"]]["continuous_success"])
            panel[key][model] = values
        sentence[model] = matched(panel["explicit"][model], panel["primary"][model], groups)
    report = {}
    for key, results in panel.items():
        contrast = {}
        for x, y in combinations(results, 2):
            # Use human-readable titles in the viewer, stable keys in JSON.
            contrast[y+"_vs_"+x] = matched(results[y], results[x], groups)
        hist = {}
        for model, values in results.items():
            tot = Counter()
            for r, v in zip(rows, values):
                tot[r["prefix_id"]] += int(v)
            hist[model] = [sum(n == i for n in tot.values()) for i in range(6)]
            check(sum(hist[model]) == 40 and sum(i*c for i, c in enumerate(hist[model])) == sum(values),
                  "broken five-seed histogram")
        report[key] = dict(contrast=contrast, by_prefix=hist)
    return dict(tasks=report, explicit_minus_implicit=sentence, diagnostic=True)
