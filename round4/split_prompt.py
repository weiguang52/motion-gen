"""Matched diagnostic on the 2k adapter, isolated from primary evaluation and promotion.

Compare identical histories + seeds with the same requested action and only a seat clause changed.
The four cells are a factorial replay of two fixed offline descriptions, not a general rewriting model.
"""
import numpy as np
import torch

from round1.codec import check
from .reproduction import grid, matched


class SplitText:
    """Per-call proxy. Never mutate a model, its parameters, or a global predictor."""
    def __init__(self, source, adapter, support, semantic):
        self.source, self.adapter = source, adapter
        self.support, self.semantic = support, semantic
        self.calls = []

    def predict(self, x, time, valid, embeddings):
        support = self.adapter.current is not None
        check(embeddings is self.support and support == (len(self.calls) % 2 == 0),
              "unexpected dual-stream call order")
        self.calls.append(support)
        return self.source.predict(x, time, valid, self.support if support else self.semantic)


def both(runner, rows, history, h, n, support, semantic):
    saved = runner.b
    proxy = SplitText(saved, runner.ad, support, semantic)
    try:
        runner.b = proxy
        x = runner.draw(rows, history, h, n, emb=support)
        check(len(proxy.calls) == 2*runner.opt["steps"], "both streams must be active")
        return x
    finally:
        runner.b = saved


def summary(rows, scores):
    expr, groups = grid(rows)
    table, changes, hits = {}, {}, {}
    for key in ("ii", "ie", "ei", "ee"):
        r = scores[key]
        check(set(r) == {x["case_id"] for x in expr}, "missing diagnostic condition")
        observations = [r[v["case_id"]] for v in expr]
        counts = {k: sum(int(o[k]) for o in observations)
                  for k in ("action_ok", "continuous_success", "seam_ok", "floor", "warning")}
        counts["side"] = sum(o["side_ok"] for o in observations if "side_ok" in o)
        counts["per_action"] = {k: sum(r[a["case_id"]]["continuous_success"]
                                    for a in expr if a["action"] == k)
                                for k in sorted({a["action"] for a in expr})}
        hits[key] = [o["continuous_success"] for o in observations]
        table[key] = counts
    # The left character selects the support stream, the right one the semantic teacher.
    for name, a, b in (("semantic_given_implicit", "ie", "ii"),
                       ("semantic_given_explicit", "ee", "ei"),
                       ("support_given_implicit", "ei", "ii"),
                       ("support_given_explicit", "ee", "ie")):
        changes[name] = matched(hits[a], hits[b], groups)
    return dict(counts=table, changes=changes, diagnostic=True)


@torch.no_grad()
def run():
    from round1.codec import sha256
    from round3.intent import EXPRESS
    from round3.protocol import bins, load_json, write
    from .baselines import OUT, PROTOCOL, init, datasets
    from .evidence import score
    from .sample import Supported, state_and_route

    init()
    sets, past = datasets()
    rows, _ = grid(sets["primary"])
    paired_text = {r["case_id"]: r for r in sets["explicit"]}
    where = OUT/"evaluation/pilot"
    frozen = load_json(where/"summary.json")
    check(sha256(where/"scores.json") == frozen["scores_sha256"] and frozen["protocol"] == PROTOCOL,
          "frozen pilot changed")
    sealed = load_json(where/"scores.json")["pilot"]
    runner = Supported(sets["primary"]+sets["explicit"], "pilot")
    scores = {name: {} for name in ("ii", "ie", "ei", "ee")}
    for h, n, implicit in bins(rows, 10):
        explicit = [paired_text[r["case_id"]] for r in implicit]
        for i, e in zip(implicit, explicit):
            check(e == dict(i, prompt="A person stays seated on the floor and "+i["prompt"][9:]),
                  "change outside experiment")
            for r in (i, e):
                j = past[r["prefix_id"]]["joints"]
                check(state_and_route(r["prompt"], j) == (2, EXPRESS), "route or state changed")
        text = {"i": runner.embeddings(implicit), "e": runner.embeddings(explicit)}
        for key, results in scores.items():
            requests = implicit if key[0] == "i" else explicit
            out = both(runner, requests, past, h, n, text[key[0]], text[key[1]])
            for x, r in zip(out.cpu().numpy(), requests):
                obs = past[r["prefix_id"]]
                check(np.array_equal(x[:h], obs["hy"]), "modified history")
                cid = r["case_id"]
                item = score(x, r, obs["rest_joints"])
                if key in ("ii", "ee"):
                    target = sealed["primary" if key == "ii" else "explicit"][cid]
                    check(all(item[k] == target[k] for k in
                          ("continuous_success", "action_ok", "seam_ok", "floor", "warning")) and
                          item.get("side_ok") == target.get("side_ok"), "matched control drift")
                check(cid not in results, "duplicate request")
                results[cid] = item
        if len(scores["ii"]) % 50 == 0:
            print("matched sentences", len(scores["ii"]), flush=True)
    runner.ad.remove()
    result = summary(rows, scores)
    write(OUT/"pilot_split.json", dict(protocol=PROTOCOL, adapter=runner.delta, scores=scores,
          summary=result, frozen=frozen["scores_sha256"]))
    print("SPLIT_VERIFIED", {k: v["continuous_success"] for k, v in result["counts"].items()},
          flush=True)


if __name__ == "__main__":
    run()
