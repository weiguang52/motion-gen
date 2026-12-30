"""Support audits for the automatic results. No new model-selection metric."""
from collections import Counter

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round4.baselines import datasets
from round4.windows import CYCLIC
from .batch import training_rows
from .clean import project
from .evidence import directory
from .extra import suite
from .phase import TARGETS
from .text import plan_text


def exposure(train, held, additional):
    prompts = {r["text"].strip().lower() for r in train}
    bare = {r["text"] for r in train if r["pool"] == "implicit"}
    marks = load_json(project()/"phases.json")["items"]
    allowed = {r["segment"] for r in train if r["pool"] == "implicit"}
    used = [r for k, r in marks.items() if k in allowed and r["use"]]
    check(len(used) == 184 and len(bare) == 20, "wrong training anchors")
    sources = {r["donor"] for r in used}
    out = dict(keys=len(bare), records=len(train), captions=len(prompts),
               selected=len(used), distinct_donors=len(sources),
               selected_per_action=dict(Counter(r["action"] for r in used)))
    for name, rows in {**held, "extra": additional}.items():
        unique = {r["prompt"].strip().lower() for r in rows if r["condition"] == "express"}
        clean = {plan_text(p, True)[1].lower() for p in unique}
        out[name] = dict(distinct=len(unique), exact=len(unique & prompts),
                         cleaned=len(clean), clean_exact=len(clean & prompts))
    return out


def ablate(mode, rows, results):
    diag = load_json(project()/(mode+"_isolate.json"))
    check(diag["adapter"] == load_json(directory(mode, "primary")/"complete.json")["adapter"],
          "different ablation")
    by_set = diag["outcomes"]
    group = [r for r in rows if r["condition"] == "express"]
    out = {}
    for tag in ("primary", "swap", "explicit"):
        on = results[tag]
        off = by_set[tag]["raw"]
        check({r["case_id"] for r in group} == set(off), "missing diagnostic example")
        totals = {}
        for action in ("all", *TARGETS):
            ids = [r["case_id"] for r in group if action == "all" or r["action"] == action]
            a, b = [[d[i]["continuous_success"] for i in ids] for d in (on, off)]
            totals[action] = dict(n=len(ids), on=sum(a), off=sum(b),
                                  gains=sum(i and not j for i, j in zip(a, b)),
                                  losses=sum(not i and j for i, j in zip(a, b)))
        out[tag] = totals
    counts = Counter()
    for r in group:
        if r["action"] not in CYCLIC:
            continue
        cid = r["case_id"]
        tag = "primary" if r["future_frames"] == 180 else "swap"
        v = by_set[tag]["raw"][cid]
        counts[r["action"]] += int(v["continuous_success"] and v["repeat"])
    out["both_halves_without_phase"] = dict(counts)
    out["without_phase_total"] = sum(counts.values())
    return out


def paired_prefixes(rows, scores):
    names = [r for r in rows if r["condition"] == "express"]
    counts = Counter()
    by_group = Counter()
    for r in names:
        ok = scores["primary"][r["case_id"]]["continuous_success"]
        counts[r["prefix_id"]] += int(ok)
        by_group[r["group"]] += int(ok)
    check(len(counts) == 40 and len(by_group) == 8, "different primary groups")
    result = dict(seeds_per_history=dict(sorted(Counter(counts.values()).items())),
                  by_group=sorted(by_group.values()))
    for key in ("primary", "explicit"):
        result[key] = dict(passes=sum(scores[key][r["case_id"]]["continuous_success"] for r in names),
                           warnings=sum(scores[key][r["case_id"]]["warning"] for r in names))
    return result


def run():
    folder = project()/"evaluation/all"
    meta = load_json(folder/"summary.json")
    check(sha256(folder/"scores.json") == meta["scores_sha256"], "scores changed")
    scores = load_json(folder/"scores.json")
    held, _ = datasets()
    additional, _, _ = suite()
    rows = held["primary"]
    context = exposure(training_rows(), held, additional)
    profiles = {k: paired_prefixes(rows, v) for k, v in scores.items()}
    comparisons = {m: ablate(m, rows, scores[m]) for m in ("r5_2k", "r5_4k")}
    out = dict(exposure=context, stability=profiles, ablation=comparisons,
               protocol=meta["protocol"], scores_sha256=meta["scores_sha256"])
    write(project()/"diagnostics.json", out)
    print("EXPOSURE", context, flush=True)
    for key, v in comparisons.items():
        print("PHASE", key, v["primary"]["all"], v["without_phase_total"], flush=True)


if __name__ == "__main__":
    run()
