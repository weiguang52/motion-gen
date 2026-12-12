"""Unseen-sequence probes and targeted one-factor diagnostics, never used for training."""
import argparse
from pathlib import Path

import numpy as np
import torch

from round1.codec import check, decode201, sha256
from round3.intent import QUIET, EXPRESS, CHANGE
from round3.metrics import expression, posture, runs
from round3.protocol import bins, load_json, write
from round4.baselines import datasets, init, record
from round4.evidence import score
from round4.sample import Supported
from round4.windows import CYCLIC
from .clean import project
from .diagnose import inspect
from .extra import CASES, suite
from .sample import STEPS, Single, parse
from .text import word_features

LOCK = "306df0eb00b415c4cd8aba7f1f22fb48b9d2dd5bad5de45e280e50ea872c9c4c"


def ordering(j, q, before):
    """Require an actual anatomical right-only wave in an uninterrupted target phase."""
    low, high, _, _ = posture(j)
    first_standing = next((a for a, b in runs(high) if b-a >= 12), len(j))
    wanted = low & (np.arange(len(j)) < first_standing) if before else high
    wave = any(expression(j[a:b], q[a:b], "wave_r") and not expression(j[a:b], q[a:b], "wave_l")
               for a, b in runs(wanted) if b-a >= 18)
    return bool(wave and first_standing < len(j))


def event(x, row, history):
    check(np.array_equal(x[:20], history["hy"]), "changed input on extra sequence")
    output = score(x, row, history["rest_joints"])
    ok = output["continuous_success"]
    if row["probe"] in ("wave_first", "rise_first"):
        c = decode201(x, history["rest_joints"])
        phase = ordering(c["joints"][20:].astype(float), c["pose_mats"][20:].astype(float),
                         row["probe"] == "wave_first")
        output["wave_in_phase"] = phase
        ok = ok and phase
    output["joint_decision"] = ok
    return output


@torch.no_grad()
def extra(mode):
    rows, past, meta = suite()
    check(meta == load_json(project()/"extra_frozen.json") and meta["checksum"] == LOCK,
          "new sequence or caption after freezing")
    init()
    old = mode == "r4_single"
    runner = Supported(rows, "pilot") if old else Single(rows, mode)
    folder = project()/"extra"
    path = folder/mode
    evidence = {}
    decisions = {}
    for r in rows:
        st, kind, motion, simple = parse(r["prompt"], past[r["prefix_id"]]["joints"])
        check(st == 2 and kind == {"express": EXPRESS, "hold": QUIET, "rise": CHANGE}[r["condition"]],
              "wrong posture classification "+r["probe"])
        decisions[r["probe"]] = dict(kind=kind, motion=motion, simple=simple)
        if r["probe"] in ("no_rise", "no_left", "no_right", "wave_first", "rise_first", "no_move"):
            check(motion == r["prompt"] and not simple, "lost polarity or order")

    def draw(cases, observations, h, n):
        y = runner.draw(cases, observations, h, n, ablation="no_teacher" if old else "none")
        for x, r in zip(y.cpu().numpy(), cases):
            evidence[r["case_id"]] = event(x, r, observations[r["prefix_id"]])
        return y

    record(folder, mode, rows, past, {"result": draw},
           dict(source=sha256(Path(__file__)), holdout=LOCK, adapter=runner.delta, batch=10))
    check(len(evidence) == 160, "lost probes")
    scores = {}
    for key, *_ in CASES:
        values = [evidence[r["case_id"]] for r in rows if r["probe"] == key]
        scores[key] = {f: sum(int(v[f]) for v in values) for f in
                       ("joint_decision", "continuous_success", "floor", "warning", "seam_ok")}
    write(path/"audit.json", dict(scores=scores, parser=decisions if not old else None, raw=evidence))
    runner.ad.remove()
    print("UNSEEN", mode, {k: v["joint_decision"] for k, v in scores.items()}, flush=True)


@torch.no_grad()
def isolate(mode):
    init()
    sets, past = datasets()
    runner = Single(sets["primary"]+sets["explicit"], mode)
    out = {}
    for tag, switch in (("primary", "no_phase"), ("swap", "no_phase"), ("explicit", "keep_posture")):
        rows = [r for r in sets[tag] if r["condition"] == "express"]
        entries = {}
        for h, n, cases in bins(rows, 10):
            y = runner.draw(cases, past, h, n, ablation=switch)
            for r, x in zip(cases, y.cpu().numpy()):
                obs = past[r["prefix_id"]]
                check(np.array_equal(x[:20], obs["hy"]), "diagnostic prefix changed")
                val = score(x, r, obs["rest_joints"])
                if n == 180 and r["action"] in CYCLIC:
                    val["repeat"] = inspect(x, h, obs["rest_joints"], r["action"])["repeat"]
                entries[r["case_id"]] = val
        check(len(entries) == 200, "missing ablation")
        counts = {k: sum(v[k] for v in entries.values())
                  for k in ("continuous_success", "floor", "seam_ok", "warning")}
        out[tag] = dict(ablation=switch, counts=counts, raw=entries)
        print(mode, switch, tag, counts, flush=True)
    # Similarities are recorded for interpretation only. Inference never receives a class label.
    texts = list(dict.fromkeys(r["prompt"] for r in sets["primary"] if r["condition"] == "express"))
    g, _, _ = runner.embeddings([{"prompt": p} for p in texts])
    words = torch.as_tensor(np.stack([word_features(p) for p in texts]), device="cuda")
    _, flags, sim, weights = runner.ad.articulation(g[len(texts):], words)
    desc = {p: dict(similarity=float(sim[i].max()), max_probability=float(weights[i].max()),
                    salience=flags[i].sigmoid().tolist()) for i, p in enumerate(texts)}
    runner.ad.remove()
    write(project()/(mode+"_isolate.json"), dict(adapter=runner.delta, outcomes=out, routing=desc))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("r4_single", *STEPS))
    parser.add_argument("--isolate", action="store_true")
    args = parser.parse_args()
    if args.isolate:
        check(args.variant in STEPS, "only students have a phase head")
        isolate(args.variant)
    else:
        extra(args.variant)
