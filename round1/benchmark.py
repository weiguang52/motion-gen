"""Lock 40 real prefix endpoints and 600 counterfactual continuations before adaptation."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from .codec import check, sha256


# Manually checked source captions + geometry. Half-open, 30 Hz. No mirror pairs.
SEGMENTS = (("002070", 23, 99), ("004947", 55, 163), ("006692", 69, 185),
            ("009905", 93, 196), ("013777", 76, 145), ("000949", 163, 260),
            ("005109", 76, 182), ("006149", 86, 171))
SEEDS = (11, 37, 83, 127, 211)
ACTIONS = (
    ("wave_r", "waves their right hand from side to side"),
    ("wave_l", "waves their left hand from side to side"),
    ("point_r", "points to the right with their right hand"),
    ("point_l", "points to the left with their left hand"),
    ("arms", "folds their arms across their chest"),
    ("open", "opens both arms to the sides"),
    ("nod", "nods their head gently"),
    ("shake", "shakes their head from side to side"),
    ("shrug", "shrugs both shoulders"),
    ("clap", "claps their hands together"),
)
CONDITIONS = ("express", "hold", "rise")
GRADES = ("support", "expression", "instruction", "boundary", "contact", "natural")
HISTORY = 20
CASES_DIGEST = "427acb70a3b0e540b05919eb30ff6ecb80b82b3a83b7d1ee118b7aaee103068f"
LOCK_DIGEST = "d171aa939cdcd9f9cedcebafa0f03e046b982555d39e8beeb2459878daa47c5c"


def token(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()


def actor(row):
    # A folder can identify a subject or a coarser provenance group. Never claim a unique person.
    return token(row["source"].rsplit("/", 1)[0])


def mapping(root):
    with (Path(root)/"mapping.csv").open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def endpoints(vectors, lo, hi):
    """Spread five distinct endpoints across each seated interval, avoiding entry/exit."""
    check(0 <= lo < hi <= len(vectors), "bounds")
    p = vectors[lo:hi, 8:74].reshape(-1, 22, 3)
    hip = p[:, 0, 1]
    above_feet = hip - p[:, [7, 8, 10, 11], 1].min(1)
    good = ((hip < .275) & (above_feet < .25) & (above_feet > -.08)
            & (p[:, 15, 1]-hip > .285) & ((p[:, [4, 5], 1]-hip[:, None]).min(1) > -.165)
            & (np.linalg.norm(p[:, [7, 8]][:, :, [0, 2]], axis=-1).max(1) > .32))
    choices = []
    for end in range(HISTORY, len(hip)+1):
        cut = slice(end-HISTORY, end)
        if not good[cut].all():
            continue
        vertical = np.abs(np.diff(hip[cut]))*30
        score = float(vertical.mean()+vertical[-4:].mean()+above_feet[end-1]*.1)
        choices.append((lo+end, score))
    check(len(choices) >= 5, "too few distinct endpoints")
    # Dynamic programming minimizes vertical motion while imposing a temporal separation.
    cache = {e: (s, (e,)) for e, s in choices}
    gap = max(6, (hi-lo-HISTORY)//7)
    for _ in range(4):
        nxt = {}
        for e, s in choices:
            possible = [(v+s, t+(e,)) for k, (v, t) in cache.items() if e-k >= gap]
            if possible:
                nxt[e] = min(possible)
        cache = nxt
    check(bool(cache), "too few separated endpoints")
    return min(cache.values())[1]


def build(root):
    rows = mapping(root)
    index = {r["id"]: r for r in rows}
    check(len(index) == len(rows), "duplicate mapping id")
    train = {r["source_group"] for r in rows if r["split"] == "train"}
    people = {actor(r) for r in rows if r["split"] == "train"}
    cases, sources, seen = [], [], set()
    for i, (sid, lo, hi) in enumerate(SEGMENTS):
        row = index[sid]
        group = token(row["source_group"])
        check(row["split"] in ("val", "test") and row["source_group"] not in train
              and row["mirrored"].lower() == "false" and float(row["fps"]) == 30, "split leak")
        path = root/"new_joint_vecs"/(sid+".npy")
        a = np.load(path, allow_pickle=False)
        check(a.shape == (int(row["frames"]), 272) and np.isfinite(a).all(), "features")
        ends = endpoints(a, lo, hi)
        sources.append(dict(id=sid, actor=actor(row), group=group, split=row["split"],
                            vector_sha256=sha256(path), base_train_actor_overlap=actor(row) in people,
                            endpoints=ends))
        for j, end in enumerate(ends):
            prefix_id = f"P{i*5+j+1:02d}"
            past = a[end-HISTORY:end]
            digest = hashlib.sha256(past.astype("<f4").tobytes()).hexdigest()
            check(digest not in seen, "duplicate prefix")
            seen.add(digest)
            action, verb = ACTIONS[(i*5+j) % len(ACTIONS)]
            duration = 90 if (j+i) % 2 == 0 else 180
            for condition, prompt, target in (
                ("express", f"A person {verb}.", action),
                ("hold", "A person remains seated on the floor and stays still.", "still"),
                ("rise", "A person gets up from the floor and remains standing.", "stand")):
                for seed in SEEDS:
                    case_id = f"{prefix_id}-{condition}-{seed}"
                    cases.append(dict(case_id=case_id, prefix_id=prefix_id, group=group,
                                      source_id=sid, start=end-HISTORY, end=end, fps=30,
                                      prefix_sha256=digest, condition=condition, action=target,
                                      prompt=prompt, future_frames=duration, seed=seed))
    check(len({s["group"] for s in sources}) == 8 and len(seen) == 40, "source count")
    check(len({c["case_id"] for c in cases}) == len(cases) == 600, "case count")
    return cases, sources


def serialized(cases):
    return "".join(json.dumps(row, sort_keys=True, separators=(",", ":"))+"\n" for row in cases)


def fingerprint(cases, sources):
    return dict(schema="floor_counterfactual_v1", count=len(cases), source_count=len(sources),
                seeds=list(SEEDS), history_frames=HISTORY, sources=sources,
                cases_sha256=token(serialized(cases)), cluster="source_group", grades=list(GRADES),
                repetitions=10000, bootstrap_seed=904, lower_quantile=.05, noninferiority_margin=.03)


def verify(root, frozen):
    cases, sources = build(root)
    expected = fingerprint(cases, sources)
    check(expected["cases_sha256"] == CASES_DIGEST and sha256(frozen/"lock.json") == LOCK_DIGEST,
          "unrecognized benchmark v1, create a new release for changed assets")
    saved = json.loads((frozen/"lock.json").read_text())
    check(saved == json.loads(json.dumps(expected)), "benchmark definition changed")
    check(sha256(frozen/"cases.jsonl") == expected["cases_sha256"], "cases modified")
    return cases, sources


def freeze(root, target):
    cases, sources = build(root)
    info = fingerprint(cases, sources)
    target.mkdir(parents=True, exist_ok=False)
    (target/"cases.jsonl").write_bytes(serialized(cases).encode())
    (target/"lock.json").write_bytes((json.dumps(info, sort_keys=True, indent=2)+"\n").encode())
    with (target/"ratings.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(("case_id", *GRADES))
        for c in cases:
            w.writerow([c["case_id"]]+[""]*len(GRADES))
    verify(root, target)
    return info


def read_grades(path, cases):
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == len(cases) and {s["case_id"] for s in rows} ==
          {c["case_id"] for c in cases}, "missing, duplicate or unknown case")
    check(all(r[k] in {"0", "1"} for r in rows for k in GRADES), "ratings must be complete binary values")
    return {s["case_id"]: np.array([int(s[k]) for k in GRADES]) for s in rows}


def paired(cases, baseline, candidate):
    """Equal weight per source, keep all repetitions from a source in the same resampled block."""
    a, b = read_grades(baseline, cases), read_grades(candidate, cases)
    groups = sorted({c["group"] for c in cases})
    rng = np.random.default_rng(904)
    ids = rng.integers(0, len(groups), (10000, len(groups)))
    out = {}
    def score(d, c):
        v = d[c["case_id"]]
        return np.r_[v, v[:3].min(), v.min()]
    for kind in (*CONDITIONS, "all"):
        pairs = []
        for g in groups:
            subset = [c for c in cases if c["group"] == g and kind in ("all", c["condition"])]
            check(len(subset) > 0, "missing source or condition")
            pairs.append([np.mean([score(d, c) for c in subset], axis=0) for d in (a, b)])
        arr = np.asarray(pairs)
        delta = arr[:, 1]-arr[:, 0]
        ci = np.quantile(delta[ids].mean(axis=1), [.025, .05, .975], axis=0)
        out[kind] = {name: dict(baseline=float(arr[:, 0, j].mean()),
                                candidate=float(arr[:, 1, j].mean()), delta=float(delta[:, j].mean()),
                                ci95=[float(ci[0, j]), float(ci[2, j])], lower95=float(ci[1, j]))
                     for j, name in enumerate((*GRADES, "semantic", "joint"))}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", type=Path)
    p.add_argument("frozen", type=Path)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--paired", type=Path, nargs=2, metavar=("BASE_CSV", "CANDIDATE_CSV"))
    a = p.parse_args()
    if a.verify or a.paired:
        cases, sources = verify(a.dataset, a.frozen)
        if a.paired:
            print(json.dumps(paired(cases, *a.paired), indent=2))
            return
        info = fingerprint(cases, sources)
    else:
        info = freeze(a.dataset, a.frozen)
    print(info["cases_sha256"], info["count"])
    print(Counter(s["split"] for s in info["sources"]))
    print([(s["id"], s["endpoints"], s["base_train_actor_overlap"]) for s in info["sources"]])


if __name__ == "__main__":
    main()
