"""Frozen 4k continuation gate. Report all failures before running another seed."""
import argparse

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round4.baselines import PROTOCOL
from round5.clean import project
from round5.loopback import BASE
from .config import output, SEEDS, PARENT, STEPS, code_id
from .sample import recipe


def criteria(raw, export, rates, ref, hand, previous, surface, old_surface):
    a, b = raw["primary"], raw["swap"]
    physical = export["native"]
    http = export["normalized"]
    tests = {}
    for name, data, target, side in (("primary", a, 180, 73), ("swap", b, 176, 76)):
        tests.update({
            name + ".express": data["express"]["passed"] >= target,
            name + ".side": data["side"] >= side,
            name + ".hold": data["hold"]["passed"] == 200,
            name + ".rise": data["rise"]["passed"] == 200,
            name + ".seam": data["seam"] == 600,
        })
    tests.update({
        "native.values": a["bitwise"] == 160,
        "native.daily": a["daily"] == 56,
        "native.semantic": a["no_history"] == 110,
        "rise.raw_rate": a["rise"]["over740"] <= 73,
        "rise.visible_wrist": physical["wrist"]["rise"] == hand["rise"]["wrist"] <= 40,
        "rise.terse": raw["crossover"]["r6back"]["passed"] >= 18,
        "hand.any_below": hand["all"]["low"] < previous["all"]["low"],
        "hand.lowest": surface["parts"].get("hand", 0) < old_surface["parts"]["hand"],
        "npy.express": http["express"]["continuous_success"] >= 178,
        "npy.side": http["side"] >= 73,
    })
    for label, item in export.items():
        tests["npy." + label + ".seam"] = item["seam"] == 600
        for condition in ("hold", "rise"):
            tests["npy." + label + "." + condition] = item[condition]["continuous_success"] == 200
    for mode in ("0_cold", "0_hot"):
        tests[mode] = rates[mode]["latency_ms"][0] <= 1.05*ref[mode]["latency_ms"][0]
    return tests


def evidence(folder, hands, role):
    manifest = load_json(folder/"summary.json")
    saved = load_json(folder/"serialized.json")
    hand = load_json(hands)
    mesh = load_json(folder/"surface.json")
    check(manifest["base"] == BASE and manifest["files"] == 72
          and manifest["variant"] == role == saved["variant"] == mesh["variant"] == hand["role"]
          and manifest["timing"] == sha256(folder/"timing.jsonl")
          and manifest["startup"] == sha256(folder/"startup.json")
          and saved["protocol"] == PROTOCOL and saved["fk_max_mm"] < .02
          and mesh["serialized_sha256"] == sha256(folder/"serialized.json")
          and hand["source_sha256"] == sha256(folder/"surface.json")
          and hand["stats"]["all"]["frames"] == mesh["stats"]["all"]["total_frames"] == 81000
          and len(saved["sha256"]) == 600 and set(saved["sha256"]) == set(hand["items"])
          == set(mesh["results"]), "HTTP evidence incomplete or from a different model")
    for key, digest in saved["sha256"].items():
        check(sha256(folder/"motions"/(key+".npz")) == digest, "modified motion "+key)
    for hit in ("cold", "hot"):
        for n in ("0", "90", "180"):
            check(manifest["stats"][n+"_"+hit]["n"] == (80 if n == "0" else 40), "timing incomplete")
    return manifest, saved["stats"], hand["stats"], mesh["stats"]["all"]


def decide(seed):
    d = output()/str(seed)
    role = "r6_"+str(seed)
    folder = d/"http/anchored"/role
    parent = project()/"anchored/r5_4k"
    prior, _, previous, old = evidence(parent, output()/"r5_hand.json", "r5_4k")
    report, http, hand, surface = evidence(folder, d/"http/hands.json", role)
    raw = load_json(d/"offline.json")
    verified = load_json(d/"verified.json")
    identity = load_json(folder/"identity.json")
    check(prior["plan"] == report["plan"] and verified["steps"] == STEPS and verified["seed"] == seed
          and identity["parent"] == verified["parent"] == PARENT
          and identity["adapter"] == verified["sha256"] and raw["scores"] == sha256(d/"scores.json")
          and identity["code"] == code_id("worker", "entry", "loopback", "graph", "text", "stages", "reach")
          and previous["rise"]["wrist"] == 81 and previous["all"]["low"] == 25262
          and old["parts"]["hand"] == 25015 and raw["base"]["primary"]["rise"]["over740"] == 146,
          "gate identity or control changed")
    for tag, n in (("primary",760), ("swap",600), ("explicit",200), ("extra",160), ("crossover",120)):
        meta = load_json(d/"predictions"/tag/"complete.json")
        check(meta["head"] == verified["sha256"] and meta["source"] == recipe()
              and meta["per_model"] == n, "sampler changed")
    tests = criteria(raw, http, report["stats"], prior["stats"], hand, previous, surface, old)
    measured = (d/"verified.json", d/"offline.json", folder/"serialized.json", folder/"summary.json",
                folder/"surface.json", d/"http/hands.json")
    result = dict(seed=seed, passed=all(tests.values()), tests=tests, parent=PARENT,
                  head=verified["sha256"], recipe=recipe(), audit=code_id("decision", "surface", "evaluate"),
                  evidence={str(p.relative_to(d)): sha256(p) for p in measured})
    out = d/"decision.json"
    if out.exists():
        check(load_json(out) == result, "inconsistent decision, keep original record")
    else:
        write(out, result)
    print("ROUND6", seed, result["passed"], "failed", [k for k in tests if not tests[k]])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    raise SystemExit(0 if decide(parser.parse_args().seed)["passed"] else 2)
