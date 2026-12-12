"""Pre-registered paired comparison and fail-closed promotion decision."""
from collections import defaultdict
import argparse

import numpy as np

from round1.codec import check, sha256
from round3.protocol import ACTIONS, EXTRA, load_json, write
from .audit import audit
from .baselines import OUT, PROTOCOL, datasets
from .evidence import REFERENCES, collect, directory
from .rules import RULE, paired, gate


def split(rows, key):
    return [r for r in rows if r["condition"] == key]


def query(items, records, field):
    return [int(records[r["case_id"]][field]) for r in items]


def counted(items, records, field):
    return sum(query(items, records, field))


def at_duration(rows, results, n):
    return {r["case_id"]: results["primary" if r["future_frames"] == n else "swap"][r["case_id"]]
            for r in rows if r["prefix_id"]}


def ground(samples):
    return dict(n=len(samples), **{k: sum(bool(a[k]) for a in samples)
                for k in ("warning", "below_warn", "above_warn")}, **{
                    k: float(np.mean([a[k] for a in samples])) if samples else None
                    for k in ("below", "above", "y_neg", "negative_m")})


def sections(rows, scores, key):
    fields = ["continuous_success", "success", "floor", "high_tail", "seam_ok"]
    if key == "express":
        fields += ["action_ok", "during_low"]
    out = {k: counted(rows, scores, k) for k in fields}
    out["n"] = len(rows)
    if key == "express":
        sides = [r for r in rows if r["action"].endswith(("_l", "_r"))]
        out.update(side=counted(sides, scores, "side_ok"),
                   side_seated=counted(sides, scores, "exact_side_floor"), n_side=len(sides))
    return out


def summarize(rows, result):
    prefs = [r for r in rows if r["prefix_id"]]
    expr = split(rows, "express")
    hold = split(rows, "hold")
    rise = split(rows, "rise")
    singles = split(rows, "no_prefix")
    daily = [r for r in singles if r["action"] in dict(EXTRA)]
    s = result["primary"]
    out = {}
    foot = {}
    conditions = {"express": expr, "rise": rise, "hold": hold}
    for k, items in conditions.items():
        check(len(items) == 200, "incorrect sample count")
        out[k] = sections(items, s, k)
        motions = [s[r["case_id"]] for r in items]
        foot[k] = ground(motions)
        foot[k+"_passed"] = ground([a for a in motions if a["continuous_success"]])
    out["explicit"] = sections(expr, result["explicit"], "express")
    out["ground"] = foot
    out["duration"] = {}
    for n in (90, 180):
        lookup = at_duration(rows, result, n)
        out["duration"][str(n)] = {k: sections(v, lookup, k) for k, v in conditions.items()}
    out["both"] = {k: sum(int(result["primary"][r["case_id"]]["continuous_success"]
                      and result["swap"][r["case_id"]]["continuous_success"]) for r in items)
                   for k, items in conditions.items()}
    out["action"] = {}
    for label, _ in ACTIONS:
        cases = [r for r in expr if r["action"] == label]
        check(len(cases) == 20, "action denominator")
        a = out["action"][label] = sections(cases, s, "express")
        a["explicit"] = counted(cases, result["explicit"], "continuous_success")
        for n in (90, 180):
            a[str(n)] = counted(cases, at_duration(rows, result, n), "continuous_success")
    by_key = defaultdict(list)
    for r in prefs:
        by_key[r["prefix_id"], r["seed"]].append(s[r["case_id"]]["continuous_success"])
    check(len(by_key) == 200 and all(len(v) == 3 for v in by_key.values()), "counterfactual pairing")
    out["all_three"] = sum(all(v) for v in by_key.values())
    out["daily"] = counted(daily, s, "success")
    out["single_actions"] = {k: counted([r for r in singles if r["action"] == k], s, "success")
                             for k, _ in ACTIONS+EXTRA}
    out["decision_metrics"] = dict(single_equal=all(s[r["case_id"]]["equal"] for r in singles),
               single=counted(singles, s, "success"), side=out["express"]["side"],
               hold=out["hold"]["continuous_success"], rise=out["rise"]["continuous_success"],
               seam=counted(prefs, s, "seam_ok"), express_warn=foot["express"]["warning"],
               passed_rise_warn=foot["rise_passed"]["warning"])
    out["p95"] = {k: float(np.percentile([s[r["case_id"]][k] for r in prefs], 95))
                   for k in ("angular_peak", "seam_deg_s", "seam_root_m", "seam_joint_m", "yaw_deg",
                             "joint_speed95", "root_speed95")}
    out["fk_mm"] = float(np.mean([s[r["case_id"]]["fk_mm"] for r in prefs]))
    return out


def differences(rows, new, base):
    expr = split(rows, "express")
    sides = [r for r in expr if r["action"].endswith(("_l", "_r"))]
    prefs = [r for r in rows if r["prefix_id"]]
    singles = split(rows, "no_prefix")
    out = {}

    def calc(items, fld, a, b, groups=8, n=None):
        return paired(query(items, a, fld), query(items, b, fld), [r["group"] for r in items],
                      n_groups=groups, per_group=n)
    for n in (90, 180):
        for key in ("express", "hold", "rise"):
            k = str(n) if key == "express" else key+"_"+str(n)
            out[k] = calc(split(rows, key), "continuous_success", at_duration(rows, new, n),
                          at_duration(rows, base, n), n=25)
    a, b = new["primary"], base["primary"]
    for k in ("express", "rise", "hold"):
        out[k] = calc(split(rows, k), "continuous_success", a, b, n=25)
    for k in ("action_ok", "floor", "warning"):
        out[k] = calc(expr, k, a, b, n=25)
    out["seam"] = calc(prefs, "seam_ok", a, b, n=75)
    # The sealed side-specific 80 cases occupy four of the eight sources.
    # The remaining four contain no unilateral prompts and cannot be imputed.
    out["side"] = calc(sides, "side_ok", a, b, groups=4, n=20)
    out["single"] = calc(singles, "success", a, b, groups=16, n=10)
    return out


def summarize_all(sets, scores):
    rows = sets["primary"]
    metrics = {k: summarize(rows, v) for k, v in scores.items()}
    check(metrics["round3"]["decision_metrics"] == dict(single_equal=False, single=98,
          side=35, hold=200, rise=96, seam=589, express_warn=56, passed_rise_warn=15),
          "Round 3 benchmark mismatch")
    check(metrics["base"]["decision_metrics"]["single"] == 110 and
          metrics["base"]["decision_metrics"]["side"] == 61 and metrics["base"]["daily"] == 56,
          "untrained control mismatch")
    check([metrics["round3"]["duration"][n]["express"]["continuous_success"]
          for n in ("90", "180")] == [34, 7], "cross-duration mismatch")
    interval = {}
    decision = {}
    for k, v in scores.items():
        interval[k] = {other: differences(rows, v, scores[other]) for other in REFERENCES if k != other}
        if k not in REFERENCES:
            decision[k] = gate(metrics[k]["decision_metrics"], interval[k]["round3"])
            if k != "pilot":
                interval[k]["pilot"] = differences(rows, v, scores["pilot"])
    return dict(metrics=metrics, interval=interval, decision=decision, rule=RULE, protocol=PROTOCOL,
                training={k: audit(k) for k in scores if k not in REFERENCES})


def compare(label):
    modes = {"refs": REFERENCES, "pilot": (*REFERENCES, "pilot"),
             "all": (*REFERENCES, "pilot", "extend", "repeat")}[label]
    sets, past = datasets()
    dest = OUT/"evaluation"/label
    check(not dest.exists(), "comparison exists")
    scores = collect(sets, past, modes)
    info = summarize_all(sets, scores)
    dest.mkdir(exist_ok=False, parents=True)
    write(dest/"scores.json", scores)
    info.update(scores_sha256=sha256(dest/"scores.json"),
                archives={k: {tag: sha256(directory(k, tag)/"complete.json") for tag in sets} for k in modes})
    write(dest/"summary.json", info)
    print("EVALUATED", label, info["decision"], sha256(dest/"summary.json"), flush=True)


def verify_decision():
    folder = OUT/"evaluation/pilot"
    old = load_json(folder/"summary.json")
    check(old["scores_sha256"] == sha256(folder/"scores.json"), "changed scores")
    check(set(old["archives"]) == {"base", "round3", "pilot"}, "wrong pilot comparison")
    sets, past = datasets()
    # Re-score all archived trajectories from their authenticated raw arrays before expansion.
    new = summarize_all(sets, collect(sets, past, (*REFERENCES, "pilot")))
    check(all(old[k] == v for k, v in new.items()), "decision failed independent recalculation")
    for mode in old["archives"]:
        for tag in sets:
            check(old["archives"][mode][tag] == sha256(directory(mode, tag)/"complete.json"),
                  "archive changed")
    return new["decision"]["pilot"]["passed"]


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("label", choices=("refs", "pilot", "all"))
    compare(arg.parse_args().label)
