"""Exploratory 4k attribution on two-by-two swapped prefixes and held-out wordings.

This set was specified after seeing the supplemental errors. Never add its
samples to the registered benchmark. Every comparison uses the same five seeds.
"""
import numpy as np
import torch

from round1.benchmark import SEEDS
from round1.codec import check, decode201, sha256
from round3.protocol import bins, load_json, write
from round4.baselines import datasets, init
from round4.evidence import score
from .clean import project
from .extra import CASES, suite
from .sample import Single, parse
from .stress import LOCK

GROUPS = (("P02", "P12"), ("X01", "X02"))


def matrix():
    sets, past = datasets()
    _, extra, reference = suite()
    check(reference["checksum"] == LOCK and reference == load_json(project()/"extra_frozen.json"),
          "extra set changed")
    past.update(extra)
    originals = [r for r in sets["primary"] if r["prefix_id"] and r["seed"] == 11]
    selected = [r for r in originals if r["prefix_id"] in GROUPS[0] and r["condition"] == "rise"]
    check(len({r["group"] for r in selected}) == 2 and all(
          r["future_frames"] == 180 for r in selected), "need two six-second references")
    tasks = {k: (kind, act, text) for k, kind, act, n, text in CASES if k in ("rise", "no_rise", "no_left")}
    intended = next(r for r in originals if r["action"] == "wave_r")
    tasks["canonical"] = ("rise", "stand", selected[0]["prompt"])
    tasks["right"] = ("express", "wave_r", intended["prompt"])
    tasks["positive"] = ("express", "wave_r", "A person waves their right hand.")
    tasks["positive_no_phase"] = tasks["positive"]
    cases = []
    for name, (kind, act, text) in tasks.items():
        for group in GROUPS:
            for pid in group:
                for seed in SEEDS:
                    cases.append(dict(case_id=f"{pid}-{name}-{seed}", prompt=text, seed=seed,
                                      prefix_id=pid, future_frames=180, condition=kind,
                                      action=act, probe=name))
    check(len(cases) == 140, "missing crossover condition")
    return cases, past


@torch.no_grad()
def run():
    init()
    rows, past = matrix()
    engine = Single(rows, "r5_4k")
    output = project()/"cross_4k"
    output.mkdir(exist_ok=False)
    extra = load_json(project()/"extra/r5_4k/audit.json")["raw"]
    registered = load_json(project()/"evaluation/all/scores.json")["r5_4k"]["primary"]
    raw, hashes, table = {}, {}, {}
    agreed = 0
    try:
        for i, (h, n, batch) in enumerate(bins(rows, 10)):
            keys = {r["probe"] for r in batch}
            group = {r["prefix_id"][0] for r in batch}
            check(len(keys) == len(group) == 1 and n == 180 and h == 20, "unpaired batch")
            key, name = keys.pop(), group.pop()
            off = key == "positive_no_phase"
            x = engine.draw(batch, past, h, n, ablation="no_phase" if off else "none").cpu().numpy()
            ids = [r["case_id"] for r in batch]
            path = output/f"pack_{i:02d}.npz"
            with path.open("xb") as f:
                np.savez(f, ids=np.array(ids), result=x)
            hashes[path.name] = sha256(path)
            for r, y in zip(batch, x):
                cid, pid = r["case_id"], r["prefix_id"]
                hist = past[pid]
                check(np.array_equal(y[:20], hist["hy"]), "changed prefix")
                v = score(y, r, hist["rest_joints"])
                j = decode201(y, hist["rest_joints"])["joints"]
                v["max_hip_step_cm"] = float(np.abs(np.diff(j[19:, 0, 1])).max()*100)
                if (name == "X" and key in ("rise", "no_rise", "no_left")) or (
                        name == "P" and key == "canonical"):
                    old = extra[cid] if name == "X" else registered[f"{pid}-rise-{r['seed']}"]
                    v["same_decision"] = bool(v["continuous_success"] == old["continuous_success"])
                    agreed += int(v["same_decision"])
                raw[cid] = v
            values = [raw[x] for x in ids]
            kind = batch[0]["condition"]
            text = batch[0]["prompt"]
            state, intent, motion, simple = parse(text, past[batch[0]["prefix_id"]]["joints"])
            summary = dict(intent=intent, unchanged=motion == text, simple=bool(simple and not off),
                           hits=sum(x["continuous_success"] for x in values),
                           endpoints=sum(x["success"] for x in values),
                           median_cm=float(np.median([x["max_hip_step_cm"] for x in values])),
                           mid=int(sum(x.get("middle_frames", 0) >= 4 for x in values)),
                           seated=sum(x["floor"] for x in values),
                           wrong=sum(x.get("wrong_only", False) for x in values))
            table.setdefault(key, {})[name] = summary
            print(key, name, kind, summary["hits"], summary["endpoints"], summary["mid"],
                  round(summary["median_cm"], 1), flush=True)
    finally:
        engine.ad.remove()
    check(len(raw) == 140 and sum("same_decision" in x for x in raw.values()) == 40, "wrong size")
    write(output/"report.json", dict(adapter=engine.delta, prompt_groups=GROUPS, summary=table,
          diagnostic=True, inputs=rows, cases=raw, files=hashes, reference_agree=agreed))
    print("CROSSOVER_OK", agreed, flush=True)


if __name__ == "__main__":
    run()
