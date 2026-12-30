"""Create a common, deterministic, private training pack for the two adapters."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from .benchmark import CASES_DIGEST, actor, mapping, token, verify
from .codec import (RIG_SHA256, check, check_canonical, decode272, encode201, encode272,
                    read_npz, sha256)


BLOCK = re.compile(r"\b(chair\w*|bench\w*|stools?|sofa\w*|couch\w*|desk\w*|table\w*|bed|"
                   r"squat\w*|crouch\w*|kneel\w*|on (?:all )?fours)\b", re.I)
SEAT = re.compile(r"\b(sit\w*|sat|seat\w*)\b", re.I)
GROUND = re.compile(r"\b(ground|floor|lotus|cross[- ]?leg\w*|indian style)\b", re.I)
ACTION = re.compile(r"\b(wav\w*|clap\w*|point\w*|nod\w*|shak\w*|shrug\w*|hand\w*|arm\w*)\b", re.I)
LOWER = re.compile(r"\b(walk\w*|stand\w*|jump\w*|step\w*|run\w*|jog\w*|legs?|foot|feet|"
                   r"sit\w*|seat\w*|knee\w*|rise\w*|chair\w*|lower\w*|floor|ground|lean\w*)\b", re.I)
PARTS = ("head", "left_arm", "right_arm")
APPROVALS = "d88ae8a6515b19ce584e142ee2dca8d9d62de94ed9a116b2d2a8c60d41b529b1"
APPROVED_TRAIN = "b1ca43ee68be5437c7ed64fd13d3bfc7f441f60813bb7ba493c945f96725f6c9"
HELD_OUT = "72a1031e18817148f5c72934f2732a5c11a3fe9bcfff34b22d9a617b986a5459"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def reference(native):
    coverage = load_json(native/"coverage.json")
    check(coverage["target_model_sha256"] == RIG_SHA256
          and coverage["inputs"] == dict(approvals=APPROVALS, manifest=APPROVED_TRAIN, heldout=HELD_OUT)
          and coverage["use_scope"] == "noncommercial_research", "unrecognized approved pool")
    ids = {r["sample_id"]: r for r in coverage["records"]}
    check(coverage["count"] == len(ids) == len(coverage["records"]) == 43, "coverage")
    first = sorted(ids)[0]
    f = native/"canonical30"/(first+".npz")
    check(sha256(f) == ids[first]["sha256"]["canonical30"], "reference checksum")
    # Read the common zero-shape rig only. No sample is admitted by this step.
    with np.load(f, allow_pickle=False) as z:
        rest = z["rest_joints"]
    check(rest.shape == (22, 3) and np.isfinite(rest).all(), "rest")
    return rest, ids


def replay_rows(root, sources, limit):
    audit = load_json(root/"build_audit.json")
    check(audit["schema"] == "humanml272_smpl_neutral0_v2" and
          audit["geometry_model_sha256"] == RIG_SHA256, "wrong v2 corpus")
    held_groups = {s["group"] for s in sources}
    held_actors = {s["actor"] for s in sources}
    allowed = set((root/"train.txt").read_text().split())
    rows = [r for r in mapping(root) if r["id"] in allowed and r["split"] == "train"
            and r["mirrored"].lower() == "false" and float(r["fps"]) == 30.
            and actor(r) not in held_actors and token(r["source_group"]) not in held_groups
            and int(r["frames"]) >= 60]
    chosen, seen = [], set()
    for r in sorted(rows, key=lambda x: token("round1:"+x["id"])):
        sid = r["id"]
        g = token(r["source_group"])
        if g in seen:
            continue
        lines = (root/"texts"/(sid+".txt")).read_text(encoding="utf8").splitlines()
        captions = []
        for line in lines:
            fields = line.split("#")
            if len(fields) < 4 or fields[2].strip() not in ("0", "0.0") or fields[3].strip() not in ("0", "0.0"):
                continue
            captions.append(fields[0].strip())
        txt = " ".join(captions)
        if not captions or BLOCK.search(txt):
            continue
        ground = SEAT.search(txt) and GROUND.search(txt)
        if SEAT.search(txt) and (not ground or re.search(
                r"\b(sit[- ]?ups?|lying|lies|laying|roll\w*|crunch\w*|push[- ]?ups?)\b", txt, re.I)):
            continue
        path = root/"new_joint_vecs"/(sid+".npy")
        x = np.load(path, allow_pickle=False, mmap_mode="r")
        check(x.shape == (int(r["frames"]), 272), "bad train shape")
        pos = x[:, 8:74].reshape(-1, 22, 3)
        hip = pos[:, 0, 1]
        if ground:
            feet = pos[:, [7, 8, 10, 11], 1].min(1)
            floor = ((hip < .26) & (hip-feet < .24) & (pos[:, 15, 1]-hip > .30)
                     & (pos[:, [4, 5], 1].min(1)-hip > -.16)
                     & (np.linalg.norm(pos[:, [7, 8]][:, :, [0, 2]], axis=-1).max(1) > .32))
            if np.convolve(floor.astype(int), np.ones(20), mode="valid").max() < 20:
                continue
            group = "floor_replay"
            caption = next((t for t in captions if GROUND.search(t) and SEAT.search(t)), None)
        elif hip.min() < .55:
            continue
        else:
            local = [t for t in captions if ACTION.search(t) and not LOWER.search(t)]
            group = "gesture_replay" if local else "full_replay"
            caption = (local or captions)[0]
        if not caption or len(caption) > 250:
            continue
        chosen.append(dict(id=sid, group=g, actor=actor(r), pool=group,
                           text=caption, split="train", parts=[], license_scope="noncommercial_research"))
        seen.add(g)
        if len(chosen) == limit:
            break
    check(len(chosen) >= min(limit, 32), "insufficient replay")
    return chosen


def approved_extra(native, ids, signed, rest, held):
    """Optional explicit per-clip approval, never infer permission from a geometry score."""
    seen = set()
    for row in signed["records"]:
        sid = row["id"]
        ref = ids[sid]
        check(sid not in seen and row["reviewed"] is True and row["geometry_checked"] is True
              and bool(row["reviewer"].strip()) and row["no_furniture_dependency"] is True, "review")
        seen.add(sid)
        meta = load_json(native/"metadata"/(sid+".json"))
        prov = meta["source_provenance"]
        check(prov["approved_id"] == sid and prov["split"] == "train" and prov["source_group"] == ref["source_group"]
              and meta["target_model_sha256"] == RIG_SHA256 and prov["source_dataset"] in
              {"Motion-X", "InterHuman-P1", "InterHuman-P2"}, "source eligibility")
        path = native/"canonical30"/(sid+".npz")
        check(sha256(path) == ref["sha256"]["canonical30"] == row["sha256"], "approval digest")
        check(token(ref["source_group"]) not in held and token(str(prov["actor"])) not in held, "held out")
        text = row["text"].strip()
        parts = row["parts"]
        check(0 < len(text) < 256 and not BLOCK.search(text), "invalid prompt")
        if row["pool"] == "local":
            check(parts and set(parts) <= set(PARTS) and not LOWER.search(text)
                  and row["local_caption_reviewed"] is True, "use localized text and verified joints")
        else:
            check(row["pool"] == "floor" and ref["route"] == "floor_candidate" and not parts
                  and row["support_posture"] == "floor_seated" and row["furniture_assisted"] == "no"
                  and row["support_hands"] in ("left", "right", "both", "none"), "unsafe full target")
        c = read_npz(path)
        check_canonical(c)
        check(np.array_equal(c["rest_joints"], rest) and len(c["joints"]) >= 30, "bad rig/duration")
        yield dict(id=sid, group=token(ref["source_group"]), actor=token(str(prov["actor"])),
                   pool=row["pool"], text=text, split="train", parts=parts,
                   license_scope="noncommercial_research"), c


def prepare(root, frozen, native, target, limit=256, approval=None):
    _, sources = verify(root, frozen)
    held = {s[k] for s in sources for k in ("actor", "group")}
    rest, ids = reference(native)
    rows = replay_rows(root, sources, limit)
    target.mkdir(parents=True, exist_ok=False)
    files = target/"features"
    files.mkdir()
    def write(row, c, source_path):
        x, _ = encode272(c)
        a = encode201(c)
        path = files/(row["id"]+".npz")
        with path.open("xb") as f:
            np.savez(f, hy=a, v2=x)
        row.update(frames=len(x), sha256=sha256(path), source_sha256=sha256(source_path))
    for row in rows:
        path = root/"new_joint_vecs"/(row["id"]+".npy")
        c = decode272(np.load(path, allow_pickle=False), rest)
        check(np.linalg.norm(c["position_residual"], axis=-1).max() < 1e-4, "v2 FK mismatch")
        write(row, c, path)
    if approval:
        for row, c in approved_extra(native, ids, load_json(approval), rest, held):
            write(row, c, native/"canonical30"/(row["id"]+".npz"))
            rows.append(row)
    check(len({r["group"] for r in rows}) == len(rows), "duplicate source")
    manifest = dict(version="round1_train_v1", license_scope="noncommercial_research",
                    rig_sha256=RIG_SHA256, frozen_sha256=CASES_DIGEST,
                    coverage_sha256=sha256(native/"coverage.json"),
                    approval_sha256=sha256(approval) if approval else None, counts=dict(Counter(
                        r["pool"] for r in rows)), held=sorted(held), records=rows)
    (target/"manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf8")
    print(manifest["counts"], sha256(target/"manifest.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "frozen", "native", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--approval", type=Path)
    args = p.parse_args()
    check(args.limit >= 32, "need at least 32 replay slots")
    prepare(args.dataset, args.frozen, args.native, args.output, args.limit, args.approval)
