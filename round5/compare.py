"""Exact comparisons using the previous promotion rules and untouched scoring code."""
import argparse

import numpy as np

from round1.codec import check, sha256
from round3.protocol import ACTIONS, load_json, write
from round4.baselines import OUT, PROTOCOL, datasets
from round4.compare import at_duration, differences, sections, split, summarize
from round4.rules import RULE, gate
from round4.windows import CYCLIC
from .clean import project
from .diagnose import aggregate
from .evidence import REFS, MODELS, collect, directory


def feet(rows, scores):
    entries = [(scores[r["case_id"]], r["future_frames"]) for r in rows]
    total = sum(n for _, n in entries)
    neg = sum(round(v["y_neg"]*n) for v, n in entries)
    return dict(cases=len(rows), frames=total, negative=neg, ratio=neg/total,
                case_average=float(np.mean([v["y_neg"] for v, _ in entries])),
                warnings=sum(v["warning"] for v, _ in entries),
                under=sum(v["below_warn"] for v, _ in entries),
                over=sum(v["above_warn"] for v, _ in entries),
                over_740=sum(v["angular_peak"] > 740. for v, _ in entries))


def details(sets, results):
    rows = sets["primary"]
    out = summarize(rows, results)
    long = at_duration(rows, results, 180)
    expr = split(rows, "express")
    out["swap"] = {k: sections(split(sets["swap"], k), results["swap"], k)
                   for k in ("express", "hold", "rise")}
    out["swap_seam"] = sum(v["seam_ok"] for v in results["swap"].values())
    out["contact"] = {}
    for tag, items in sets.items():
        out["contact"][tag] = {key: feet(split(items, key), results[tag])
                               for key in {r["condition"] for r in items}}
    for action, _ in ACTIONS:
        group = [r for r in expr if r["action"] == action]
        block = out["action"][action]
        block["diagnostic"] = aggregate([results["primary"][r["case_id"]]["movement"] for r in group])
        block["foot"] = {}
        for tag, records in sets.items():
            part = [r for r in records if r["condition"] == "express" and r["action"] == action]
            block["foot"][tag] = feet(part, results[tag])
        if action in CYCLIC:
            v = [long[r["case_id"]] for r in group]
            both = sum(x["continuous_success"] and x["movement"]["repeat"] for x in v)
            block["sustain"] = dict(early=sum(x["movement"]["early"] for x in v),
                                    late=sum(x["movement"]["late"] for x in v),
                                    both=both, n=len(v))
    out["sustained"] = sum(out["action"][k]["sustain"]["both"] for k in CYCLIC)
    out["explicit_consistent"] = sum(
        results["primary"][r["case_id"]]["continuous_success"] ==
        results["explicit"][r["case_id"]]["continuous_success"] for r in expr)
    return out


def compare(label):
    modes = REFS if label == "controls" else MODELS
    dest = project()/"evaluation"/label
    check(not dest.exists(), "comparison exists")
    sets, past = datasets()
    scores = collect(sets, past, modes)
    stats = {m: details(sets, scores[m]) for m in modes}
    check(stats["pilot"]["express"]["continuous_success"] == 127
          and stats["r4_single"]["express"]["continuous_success"] == 112
          and stats["pilot"]["sustained"] == 4, "R4 control mismatch")
    old = load_json(OUT/"evaluation/all/scores.json")["round3"]
    rows = sets["primary"]
    intervals = {m: {k: differences(rows, scores[m], scores[k]) for k in modes if m != k}
                 for m in modes}
    decision = {}
    for mode in modes:
        out = stats[mode]
        intervals[mode]["round3"] = differences(rows, scores[mode], old)
        dm = out["decision_metrics"]
        decision[mode] = gate(dm, intervals[mode]["round3"])
        check(dm["single_equal"] and dm["single"] == 110 and out["daily"] == 56, "single regression")
        print(mode, dm, "expr", out["express"]["continuous_success"], "sustained", out["sustained"],
              "action", [x["continuous_success"] for x in out["action"].values()], flush=True)
    dest.mkdir(exist_ok=False, parents=True)
    write(dest/"scores.json", scores)
    hashes = {k: {tag: sha256(directory(k, tag)/"complete.json") for tag in sets} for k in modes}
    info = dict(metrics=stats, interval=intervals, decision=decision, protocol=PROTOCOL, rule=RULE,
                archives=hashes, scores_sha256=sha256(dest/"scores.json"))
    write(dest/"summary.json", info)
    print("VERIFIED", label, sha256(dest/"summary.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label", choices=("controls", "all"))
    compare(p.parse_args().label)
