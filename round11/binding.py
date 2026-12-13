"""Common, development-only research choice. The blind roster is never scored here."""
from round1.codec import check, sha256
from round3.protocol import load_json, write
from round5.clean import digest
from round9.bridge import roster
from round10.binding import verified as frozen, install as bind
from .early import build, TRIALS
from .paths import code, root, tenth, SEEDS


def recipe():
    return code("paths", "entry", "worker", "packing", "early", "release", "binding", "single", "bridge",
                "dev", "pilot", "onset", "blind", "challenge", "inventory")


def rank(both):
    # Development engineering criteria only. They do not redefine acceptance.
    safety = all(v["speed"]["peak_events"] == v["speed"]["join_events"] == 0
                 and v["study"]["seams"] == 264 and v["display"]["seams"] == 264
                 and sum(t["any_hit"] for t in v["contact"].values()) == 0 for v in both)
    envelope = max(v["speed"]["join"][-1] for v in both)
    primary = sum(v["study"]["passed"] for v in both)
    surface = sum(v["display"]["salute"] for v in both)
    claps = sum(v["study"]["repeat"] for v in both)
    full = sum(v["arms"]["wave"]["full"] for v in both)
    single = sum(v["arms"]["point"]["single"] for v in both)
    # Compare quality within the same physical envelope. Do not chase a one-clip
    # advantage by speeding up the whole launch, or pass by suppressing motion.
    valid = (safety and envelope < 150 and primary >= 480 and surface >= 40 and claps >= 42
             and full >= 72 and single >= 72)
    cost = max(v["speed"]["change"][-1] for v in both)
    start = max(v["speed"]["release"][-1] for v in both)
    return [int(valid), -cost, -start, primary, full+single, claps, surface]


def choose():
    parent = load_json(tenth()/"selection.json")
    scores = {}
    for stage in TRIALS:
        p = root()/f"trial_{stage}.json"
        report = load_json(p)
        check(report["methods"] == code("dev", "release", "pilot", "onset", "early")
              and report["tag"] == stage, "development method drift")
        for seed in SEEDS:
            folder = root()/"trials"/f"{stage}_{seed}"
            m = report["results"][str(seed)]
            check(sha256(folder/"scores.json") == m["source"] and
                  all(sha256(folder/f) == h for f,h in m["files"].items()), "development file drift")
        scores[stage] = dict(source=sha256(p), rank=rank(list(report["results"].values())))
    winner = max(scores, key=lambda k: scores[k]["rank"])
    check(scores[winner]["rank"][0] == 1, "no eligible development configuration")
    tasks = {k: digest(v) for k, v in roster().items()}
    check(tasks == parent["roster"] and parent["stage"] == "c720", "wrong R10")
    for s in SEEDS:
        _, meta = frozen(s)
        check(meta["sha256"] == parent["models"][str(s)], "wrong weights")
    return dict(stage=winner, candidates=scores, models=parent["models"], code=recipe(), roster=tasks,
                previous=sha256(tenth()/"selection.json"), held_plan=sha256(root()/"challenge.json"),
                blind_key_commit=sha256(root()/"private"/"sides.json"),
                approved_for_replay=True, training_steps=0)


def lock():
    data = load_json(root()/"selection.json")
    check(data["code"] == recipe() and data["previous"] == sha256(tenth()/"selection.json")
          and data["approved_for_replay"] and data["held_plan"] == sha256(root()/"challenge.json")
          and data["blind_key_commit"] == sha256(root()/"private"/"sides.json"), "selection drift")
    return data


def install(field, seed):
    s = lock()
    weights = bind(field, seed)
    check(weights == s["models"][str(seed)], "wrong parent")
    return build(field, s["stage"]), weights


if __name__ == "__main__":
    data = choose()
    dest = root()/"selection.json"
    if dest.exists():
        check(load_json(dest) == data, "changed selection")
    else:
        write(dest, data)
    print("LOCKED", data["stage"], sha256(dest), [v["rank"] for v in data["candidates"].values()])
