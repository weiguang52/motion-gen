"""Exploratory wave probe. Keep the original language and a single symmetric alternative."""
import argparse

import numpy as np
import torch

from round1.codec import check
from round3.protocol import ACTIONS, bins, load_json, write
from .baselines import datasets, init, OUT, PROTOCOL
from .evidence import score
from .rules import paired
from .sample import Supported, RUNS


def prompts(rows):
    histories = [r for r in rows if r["condition"] == "express" and r["action"] in ("wave_r", "wave_l")]
    check(len(histories) == 40, "wrong matched controls")
    for side in ("right", "left"):
        action = "wave_"+side[0]
        for name, phrase in (("original", dict(ACTIONS)[action]),
                             ("repeated", f"raises their {side} hand and waves it back and forth several times")):
            for h in histories:
                for duration in (90, 180):
                    yield dict(h, future_frames=duration, prompt="A person "+phrase+".", action=action,
                               source_case=h["case_id"], wording=name,
                               case_id=f'{h["case_id"]}_{action}_{duration}_{name}')


@torch.no_grad()
def run(mode):
    init()
    sets, past = datasets()
    rows = list(prompts(sets["primary"]))
    check(len(rows) == len({r["case_id"] for r in rows}) == 320, "paired grid")
    parent = "pilot" if mode == "pilot" else "all"
    sealed = load_json(OUT/"evaluation"/parent/"scores.json")
    runner = Supported(sets["primary"]+rows, mode)
    scores = {"base": {}, mode: {}}
    controls = {r["case_id"]: r for r in sets["primary"]}
    for h, n, rr in bins(rows, 10):
        for model, option in (("base", "native"), (mode, "none")):
            moves = runner.draw(rr, past, h, n, ablation=option).cpu().numpy()
            for x, r in zip(moves, rr):
                hist = past[r["prefix_id"]]
                check(np.array_equal(x[:h], hist["hy"]), "changed input")
                item = score(x, r, hist["rest_joints"])
                cid = r["source_case"]
                if r["wording"] == "original" and controls[cid]["action"] == r["action"]:
                    tag = "primary" if controls[cid]["future_frames"] == n else "swap"
                    check(all(item[k] == sealed[model][tag][cid][k] for k in
                          ("continuous_success", "floor", "action_ok", "side_ok", "seam_ok")),
                          "original wording drift")
                scores[model][r["case_id"]] = item
        if len(scores[mode]) % 80 == 0:
            print("matched", mode, len(scores[mode]), flush=True)
    runner.ad.remove()
    metric = {}
    for model, result in scores.items():
        metric[model] = {}
        for action in ("wave_r", "wave_l"):
            for n in (90, 180):
                subsets = [[r for r in rows if r["action"] == action and r["future_frames"] == n
                           and r["wording"] == label] for label in ("original", "repeated")]
                check([r["source_case"] for r in subsets[0]] == [r["source_case"] for r in subsets[1]]
                      and len(subsets[0]) == 40, "not matched")
                label = action+"_"+str(n)
                stats = metric[model][label] = {}
                for k in ("side_ok", "continuous_success", "wrong_only", "floor"):
                    a, b = [[int(result[r["case_id"]][k]) for r in ss] for ss in subsets]
                    groups = [r["group"] for r in subsets[0]]
                    stats[k] = dict(original=sum(a), repeated=sum(b),
                                    difference=paired(b, a, groups, n_groups=4, per_group=10))
                print(model, label, [(stats[k]["original"], stats[k]["repeated"])
                      for k in ("side_ok", "continuous_success")], flush=True)
    write(OUT/(mode+"_wording.json"), dict(protocol=PROTOCOL, adapter=runner.delta,
          exploratory=True, inputs=rows, scores=scores, counts=metric))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=RUNS)
    run(p.parse_args().mode)
