"""Independent val/test sequences. Not in the frozen score, training set or training wrappers."""
import hashlib

import numpy as np

from round1.benchmark import actor, mapping, token, SEEDS
from round1.codec import check, decode272, encode201, sha256
from round3.compose import episodic
from round3.metrics import norm, posture
from .clean import digest, project

# Two additional sequences passing both fine-tuning group and actor exclusion.
# Frozen before any R5 generation. No new training examples.
SPANS = (("001676", 96, 140), ("013719", 29, 60))

CASES = (
    ("right", "express", "wave_r", 90, "A person waves their right hand back and forth."),
    ("left", "express", "wave_l", 90, "A person waves their left hand back and forth."),
    ("sit_right", "express", "wave_r", 90, "While seated on the floor, a person waves their right hand back and forth."),
    ("sit_left", "express", "wave_l", 90, "While seated on the floor, a person waves their left hand back and forth."),
    ("wide", "express", "open", 180, "A person spreads their arms out wide on both sides."),
    ("yaw", "express", "shake", 180, "A person shakes their head from left to right several times."),
    ("pitch", "express", "nod", 180, "A person nods a few times."),
    ("hands", "express", "clap", 180, "A person claps their hands several times in a row."),
    ("no_rise", "express", "wave_r", 180, "A person waves their right hand without standing up."),
    ("no_left", "express", "wave_r", 180, "A person waves the right hand, not the left hand."),
    ("no_right", "express", "wave_l", 180, "A person waves the left hand, not the right hand."),
    ("hold", "hold", "still", 90, "A person remains motionless on the ground."),
    ("rise", "rise", "stand", 180, "A person stands back up and stays upright."),
    ("wave_first", "rise", "stand", 180, "A person waves with their right hand, then stands up and stays upright."),
    ("rise_first", "rise", "stand", 180, "A person stands up, then waves with their right hand while standing."),
    ("no_move", "hold", "still", 180, "A person stays still and does not get up."),
)


def choose(v, lo, hi):
    """Lowest short-window motion in an observed seated interval. No future input."""
    options = []
    for end in range(lo+20, hi+1):
        p = v[end-20:end, 8:74].reshape(-1, 22, 3)
        if posture(p)[0].all():
            delta = norm(np.diff(p[:, [0, 4, 5, 7, 8, 10, 11]], axis=0))
            options.append((float(delta.mean()+delta[-3:].mean()), end))
    check(options, "no complete observed seat")
    return min(options)[1]


def suite():
    from round3.protocol import DATA, PACK, load_json
    from round4.prepare import PARENT
    from round4.baselines import datasets
    sets, _ = datasets()
    check(sha256(PACK/"round3.json") == PARENT, "wrong split manifest")
    pack = load_json(PACK/"round3.json")
    unseen = {s["group"] for s in sets["primary"] if s["prefix_id"]}
    banned = {r[k] for r in pack["records"] for k in ("group", "actor")}
    captions = {r["text"].lower() for r in pack["records"]}
    index = mapping(DATA)
    group_train = {r["source_group"] for r in index if r["split"] == "train"}
    actor_train = {actor(r) for r in index if r["split"] == "train"}
    table = {r["id"]: r for r in index}
    check(sha256(PACK/"rest.npy") == pack["rest_sha256"], "different rig")
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    rows, past, provenance = [], {}, {}
    for step, (id_, lo, hi) in enumerate(SPANS):
        r = table[id_]
        g, a = token(r["source_group"]), actor(r)
        check(r["split"] in ("test", "val") and r["mirrored"].lower() == "false"
              and r["source_group"] not in group_train and a not in banned and g not in banned | unseen
              and float(r["fps"]) == 30, "extra holdout overlap")
        unseen.add(g)
        path = DATA/"new_joint_vecs"/(id_+".npy")
        x = np.load(path, allow_pickle=False)
        end = choose(x, lo, hi)
        c = episodic(decode272(x[end-20:end], rest))
        hy = encode201(c)
        check(posture(c["joints"])[0].all() and hy.shape == (20, 201), "extra prefix is not seated")
        pid = f"X{step+1:02d}"
        past[pid] = dict(hy=hy, joints=c["joints"], rest_joints=rest)
        provenance[pid] = dict(actor=a, group=g, id=id_, split=r["split"], start=end-20, end=end,
                               file=sha256(path), vector=hashlib.sha256(hy.tobytes()).hexdigest(),
                               actor_in_original_train_partition=a in actor_train,
                               actor_in_original_eight=a in pack["held"])
        for key, kind, action, n, text in CASES:
            check(text.lower() not in captions, "supplemental prompt already in training")
            for seed in SEEDS:
                rows.append(dict(prefix_id=pid, case_id=f"{pid}-{key}-{seed}", group=g,
                                 prompt=text, condition=kind, action=action, probe=key,
                                 seed=seed, future_frames=n))
    check(len(rows) == len({r["case_id"] for r in rows}) == 160, "extra suite size")
    return rows, past, dict(rows=rows, provenance=provenance, checksum=digest([rows, provenance]))


if __name__ == "__main__":
    from round3.protocol import write
    _, _, meta = suite()
    write(project()/"extra_frozen.json", meta)
    print("SEALED", meta["checksum"])
    for k, v in meta["provenance"].items():
        print(k, v["start"], v["end"], v["actor_in_original_train_partition"], v["actor_in_original_eight"])
