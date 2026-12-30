"""Combine trusted, hash-locked offline artifacts. Write to a new private directory."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from round1.benchmark import verify, token, mapping, CASES_DIGEST
from round1.codec import read_npz, sha256, check, check_canonical, RIG_SHA256
from round1.prepare import BLOCK, load_json
from .compose import H, VERBS, features, episodic, redact, fit, branch
from .intent import route, EXPRESS, CHANGE

OLD_HASH = "c93f251e97a0f9cb0bec069f6f0f0dd323b9ae10175519dfee0cdeac7f30d23b"
POSE = re.compile(r"\b(?:sit\w*|sat|seat\w*|crouch\w*|squat\w*|kneel\w*|chair\w*)\b", re.I)
SUPPORT = re.compile(r"\b(?:sit\w*|seat\w*|floor|ground|chair\w*|stool\w*)\b", re.I)
SCOPE = "noncommercial_research"
SCHEMA = "round3-paired-v1"


def save(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def input_digest(x):
    return hashlib.sha256(b"".join(np.ascontiguousarray(x[k][:H], dtype="<f4").tobytes()
                                   for k in ("hy", "v2"))).hexdigest()


def observed_text(row):
    kind = row["kind"]
    if kind == "local":
        return "A person " + VERBS[row["action"]][0] + "."
    if kind == "rise":
        return ("A person stands back up from the ground and holds a standing position."
                if int(row["sample_id"][-2:], 16) % 2 else
                "A person rises from the floor to stand upright.")
    if kind == "sit":
        return "A person lowers from standing to a seated position on the floor."
    if kind == "quiet":
        return "A person sits quietly on the ground without moving."
    src = row["source_provenance"]
    key = src["source_id"].lower()
    if src["dataset"] == "bones_seed":
        phrase = "adjusts the hands"
    elif src["dataset"] == "interhuman":
        phrase = "interacts with another person"
    elif "neck" in key:
        phrase = "stretches the neck"
    elif "feet" in key:
        phrase = "stretches forward toward the feet"
    else:
        phrase = "stretches the upper body"
    return "A person stays seated on the floor and " + phrase + "."


def build(dataset, frozen, base, supplement, expected, target, *, seed=3911):
    _, sources = verify(dataset, frozen)
    held = {s[k] for s in sources for k in ("actor", "group")}
    test_groups = {token(r["source_group"]) for r in mapping(dataset) if r["split"] != "train"}
    check(sha256(base/"round2.json") == OLD_HASH, "unexpected replay pack")
    check(sha256(supplement/"manifest.json") == expected, "supplement checksum")
    old = load_json(base/"round2.json")
    new = load_json(supplement/"manifest.json")
    check(new["schema"] == "canonical30_floor_research_v3" and new["redistribute"] is False
          and new["previous_sha256"] == OLD_HASH and new["bench"] == CASES_DIGEST
          and new["held"] == sorted(held) == old["held"]
          and new["rig_sha256"] == old["rig_sha256"] == RIG_SHA256, "identities")
    check(load_json(supplement/"verified.json")["sha256"] == expected, "unverified supplement")
    src = new["records"]
    subsets = {r["source_provenance"]["source_group"] for r in src}
    target.mkdir(exist_ok=False, parents=True)
    root = target/"features"
    root.mkdir()
    rows, exclusions, audit = [], Counter(), Counter()
    pairs, local = [], defaultdict(list)
    history, used = {}, set()
    rest = None
    rng = np.random.default_rng(seed)

    def emit(sid, motion, pool, text, group, actor, parents, parts=(), action=None,
             paired=None, derived=False, phase=None, donor_window=None):
        check(re.fullmatch(r"[a-zA-Z0-9_-]+", sid) and sid not in used, "duplicate sample")
        used.add(sid)
        n = len(motion["hy"])
        check(group not in held | test_groups and actor not in held, "source leakage")
        check(not BLOCK.search(text) and len(text) < 256, "unsafe caption")
        if pool == "implicit":
            check(not SUPPORT.search(text), "support in implicit caption")
        h = min(H, n//2) if pool in ("low", "rise", "quiet", "implicit", "explicit",
                                     "still_pair", "rise_pair") else 0
        intent = route(text, seated=(h > 0), phase=phase)
        if paired:
            check(h == H, "wrong paired prefix length")
            prefix = input_digest(motion)
            check(history.setdefault(paired, prefix) == prefix, "counterfactual prefix changed")
        p = root/(sid+".npz")
        with p.open("xb") as f:
            np.savez(f, hy=motion["hy"], v2=motion["v2"])
        rows.append(dict(id=sid, group=group, actor=actor, parents=parents, pool=pool, text=text,
                         parts=list(parts), derived=derived, phase=phase, intent=intent, paired=paired,
                         action=action, donor_window=donor_window, prefix=h, frames=n, split="train", license_scope=SCOPE,
                         sha256=sha256(p)))

    for row in old["records"]:
        k, sid = row["pool"], row["id"]
        if row["group"] in test_groups:
            exclusions["original crosses split"] += 1
            continue
        if row["group"] in subsets:
            exclusions["source present in supplement"] += 1
            continue
        if k in ("floor_replay", "descend", "rise"):
            exclusions["replace former partial transition"] += 1
            continue
        if k.endswith("_replay") and POSE.search(row["text"]):
            exclusions["ambiguous support replay"] += 1
            continue
        f = base/"features"/(sid+".npz")
        check(sha256(f) == row["sha256"], "replay checksum")
        a = read_npz(f)
        if k == "floor":
            phase = "prepare_rise" if "preparation to get up" in row["text"] else "floor"
            pool = "low"
        else:
            phase = "local" if k == "local" else "replay"
            pool = k
        emit(sid, a, pool, row["text"], row["group"], row["actor"],
             [row.get("parent_id", sid)], row["parts"], phase=phase)

    for r in src:
        s, kind, sid = r["source_provenance"], r["kind"], r["sample_id"]
        sc = r["license_scope"]
        check(s["split"] == "train" and not s["furniture"] and not r["derived"]
              and sc["purpose"] == SCOPE and sc["redistribute"] is False
              and sc["dataset"] == s["dataset"], "ineligible source")
        f = supplement/("local30" if kind == "local" else "canonical30")/(sid+".npz")
        check(f.resolve().parent.parent == supplement.resolve() and sha256(f) == r["sha256"],
              "invalid input path")
        a = read_npz(f)
        pool = kind
        paired = None
        if kind == "local":
            check(r["training_scope"] == "local_only", "unauthorized channel")
            z = redact(a, r["parts"])
            local[r["action"]].append((r, a))
        else:
            check_canonical(a)
            if rest is None:
                rest = a["rest_joints"]
            check(np.array_equal(a["rest_joints"], rest), "different skeleton")
            c = episodic(a)
            z = features(c, r["prefix_frames"])
            if kind == "rise" and r["quality"].get("paired"):
                paired = sid
                pool = "rise_pair"
                pairs.append((r, c))
        emit(sid, z, pool, observed_text(r), s["source_group"], s["actor"],
             [sid], r["parts"], r["action"], paired=paired, phase=kind)

    check(set(local) == set(VERBS) and pairs, "missing expression category or paired histories")
    rows_by_action = Counter()
    for k in local:
        rng.shuffle(local[k])
    used_donors = Counter()
    for i, (parent, c) in enumerate(pairs):
        sid = parent["sample_id"]
        s = parent["source_provenance"]
        quiet = branch(c, (90, 180)[i % 2])
        emit(sid+"_still", features(quiet, H), "still_pair",
             "A person remains motionless in the same position.",
             s["source_group"], s["actor"], [sid], paired=sid, derived=True, phase="quiet")
        # Four distinct expressions per anchor if geometrically feasible. One origin
        # per donor. Repeated use does not create new independent recordings.
        made = 0
        order = sorted(rng.permutation(list(VERBS)), key=lambda k: rows_by_action[k])
        for action in order:
            candidates = sorted(local[action], key=lambda t: used_donors[t[0]["sample_id"]])
            for r, d in candidates[:16]:
                if s["source_group"] == r["source_provenance"]["source_group"]:
                    continue
                v, interval = fit(c, d, r["parts"], action)
                if v is None:
                    audit["unsafe_or_unverified"] += 1
                    continue
                uid = r["sample_id"]
                phrase = VERBS[action][(i+made) % 2]
                z = features(v, H)
                for name, pre in (("implicit", ""), ("explicit", "stays seated on the ground and ")):
                    emit(sid+"_"+action+"_"+name, z, name, "A person "+pre+phrase+".",
                         s["source_group"], s["actor"], [sid, uid], action=str(action),
                         paired=sid, derived=True, phase="express", donor_window=interval)
                used_donors[uid] += 1
                rows_by_action[action] += 1
                made += 1
                break
            if made == 4:
                break
        check(made > 0, "incomplete pair")
    check(route("in preparation to get up", seated=True) == EXPRESS and
          route("stands back up", seated=True) == CHANGE, "support routing")
    check(rest is not None and len(history) == len(pairs), "history count")
    np.save(target/"rest.npy", rest, allow_pickle=False)
    out = dict(schema=SCHEMA, seed=seed, previous_sha256=OLD_HASH, release_sha256=expected,
               frozen_sha256=CASES_DIGEST, held=sorted(held), rig_sha256=RIG_SHA256,
               rest_sha256=sha256(target/"rest.npy"), counts=dict(Counter(r["pool"] for r in rows)),
               history=history, expressions=dict(rows_by_action), local_used=len(used_donors),
               excluded=exclusions, audit=audit, records=rows, license_scope=SCOPE)
    save(target/"round3.json", out)
    print("BUILT", sha256(target/"round3.json"), len(rows), out["counts"], out["expressions"],
          len(history), len(used_donors), exclusions, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "frozen", "base", "supplement", "target"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--expected", required=True)
    build(**vars(parser.parse_args()))
