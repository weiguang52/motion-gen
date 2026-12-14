"""Independent diagnostic replay. Report both routes, never pick a better draw."""
import argparse
import json

import numpy as np
import torch

from round1.codec import check, sha256, decode201
from round3.intent import EXPRESS, CHANGE
from round3.protocol import load_json
from round5.rig import rebase
from .audit import motion, verified
from .histories import rigs
from .intervene import check_trace
from .paths import root, code, record, SEEDS
from .surface import bootstrap, per_frame
from .metrics import evaluate, DEEP
from .plan import load


def sample(out, i, row, evidence, ref, study, display):
    files = (out/f"raw_{i:04d}.npy", out/f"response_{i:04d}.npy")
    check([sha256(p) for p in files] == [evidence["raw"], evidence["sha"]] and
          evidence["cid"] == row["case_id"], "intervention identity")
    raw, x = [np.load(p, allow_pickle=False) for p in files]
    if evidence["forced"] == evidence["base"]:
        check(np.array_equal(x, ref["native"]), "not the original motion")
    # Both variants use the world pelvis of the study rig, before and after decode.
    before = rebase(raw, study, display)[0]
    a = evaluate(np.concatenate((ref["past"], x)), display, row)
    first = x[0, :3].copy()
    first[1] += evidence["shift"]
    # Pure algebra: what would returning the decoder's unanchored translation cost?
    # No adjustment is applied to the actual clip.
    result = dict(task=a["task"], seated=a["low_tail"], high=a["high_tail"],
                  end=a["hip_end_m"], seam=a["seam"], peak=a["shoulder"]["peak"], turn=a["turns"],
                  cost_m=float(np.linalg.norm(first-ref["past"][-1, :3])))
    return before, x, result


@torch.inference_mode()
def run(seed, verify):
    role = "r11_"+str(seed)
    out = root()/"intervention"/role
    p = out/"complete.json"
    d = load_json(p)
    formal, meta = verified(role)
    study, display = rigs()
    check(d["role"] == role and d["formal"] == sha256(formal/"responses.json")
          and d["code"] == code("entry", "trace", "intervene")
          and d["trace"] == sha256(out/"trace.jsonl"), "changed measurement")
    traces = [json.loads(t) for t in (out/"trace.jsonl").read_text().splitlines()]
    check(len(traces) == len(d["rows"]) == 512, "missing pairs")
    model, mask, *parts = bootstrap()
    jobs = [r for r in load()["rows"] if r["phase"] == "down"]
    results = {}
    for j, row in enumerate(jobs):
        cid = row["case_id"]
        received = meta["rows"][cid]
        z = motion(formal, cid, received)
        pair = {}
        for i in (2*j, 2*j+1):
            e = d["rows"][str(i)]
            check_trace(traces[i], i, received["route"]["intent"])
            check(e["forced"] == traces[i]["forced"] and e["base"] == traces[i]["original"] and
                  e["input"] == received["input"], "different input")
            raw, x, r = sample(out, i, row, e, z, study, display)
            data = torch.as_tensor(np.concatenate((raw, x)), device="cuda", dtype=torch.float32)
            low, err = per_frame(model, data, mask, *parts)
            before, after = np.split(low, 2)
            check(err.max() < 2.e-5 and abs(float(after[:, 0].min())-e["mesh"]) < 2.e-5,
                  "diagnostic surface disagreement")
            for t, v in (("pre", before), ("post", after)):
                r[t] = dict(body=float(v[:, 0].min()), palm=float(v[:, 1].min()),
                            foot=float(v[:, 2].min()), seat=float(np.median(v[-15:, 3])),
                            unsafe=bool((v[:, 1:3] < DEEP).any()),
                            late=bool((v[6:, 1:3] < DEEP).any()))
            pair["express" if e["forced"] == EXPRESS else "change"] = r
        check(len(pair) == 2, "missing counterfactual")
        results[cid] = dict(observed=received["route"]["intent"], **pair)
    check(len(results) == 256, "wrong scope")
    record(root()/("explain_"+role+".json"), dict(rows=results, identity=sha256(p),
           code=code("explain", "metrics", "surface")), verify)
    for arm in ("express", "change"):
        v = [item[arm] for item in results.values()]
        print("CROSSOVER", role, arm, "arrived", sum(x["seated"] for x in v), "complete",
              sum(x["task"] for x in v), "penetration before/after",
              sum(x["pre"]["unsafe"] for x in v), sum(x["post"]["unsafe"] for x in v))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.seed, a.verify)
