"""Frozen, non-mirrored, held-out final 20 frames. Never trim a bad endpoint to get a pass."""
import argparse
from collections import Counter
from pathlib import Path
import os

import numpy as np

from round1.benchmark import mapping, actor, token
from round1.codec import (check, sha256, read_npz, RIG_SHA256, decode272, encode201, decode201)
from round3.metrics import posture, norm
from round3.protocol import DATA, PACK, load_json
from round5.rig import STUDY, WOOD, rebase
from round9.bridge import fingerprint
from .paths import root, record, code

# Includes older development corpora, even if training filtered them further.
SOURCES = (
    "CB/pack1/manifest.json", "CB/pack2/manifest.json",
    "O/round2_issue10_20261212/pack/manifest.json", "O/round2_issue10_20261212/pack/round2.json",
    "Q/pack/round3.json", "Q/trainpack/round3.json", "T/supplement/manifest.json",
    "U/delta/manifest.json", "N/short/manifest.json", "J/donors/manifest.json", "J/bank.json",
)


def excluded():
    groups, actors, docs = set(), set(), {}
    for name in SOURCES:
        k, f = name.split("/", 1)
        path = Path(os.environ[k])/f
        doc = load_json(path)
        values = doc.get("records") or doc["rows"]
        groups.update(r["group"] for r in values)
        actors.update(r["actor"] for r in values)
        docs[name] = sha256(path)
    return groups, actors, docs


def rigs():
    f = Path(os.environ["HYROOT"])/"scripts/gradio/static/assets/dump_wooden/j_template.bin"
    check(sha256(PACK/"rest.npy") == STUDY and sha256(f) == WOOD, "unexpected rest joints")
    return (np.load(PACK/"rest.npy", allow_pickle=False).astype("f4"),
            np.fromfile(f, dtype="f4").reshape(-1, 3)[:22].copy())


def tail(raw, rig):
    check(raw.shape == (20, 272) and np.isfinite(raw).all(), "invalid source")
    x = raw.astype("<f4", copy=True)
    # Only zero the unknown increment before this window as in round1.prefixes.
    x[0, :2] = x[0, 74:140] = 0.
    x[0, 2:8] = np.eye(3)[:2].ravel()
    c = decode272(x, rig)
    err = float(norm(c["position_residual"]).max())
    check(err < 1.e-4, "source FK mismatch")
    return encode201(c), err


def candidate(raw, study, display):
    hy, err = tail(raw, study)
    j = decode201(hy, study)["joints"].astype(float)
    _, native = rebase(hy, study, display)
    for points in (j, native):
        if not posture(points)[1].all():
            return None
    y = j[:, 0, 1]
    v = float(norm(np.diff(j[:, 0, [0, 2]], axis=0)).mean()*30)
    w = float(norm(np.diff(j[:, 20:22]-j[:, :1], axis=0)).mean()*30)
    if np.ptp(y) >= .06 or v > .20 or w > 2.:
        return None
    return hy, dict(speed=v, wrists=w, activity="moving" if w > .25 else "calm",
                    source_error_mm=err*1000., height_m=float(np.median(y)))


def select(candidates):
    chosen, actors, groups = [], set(), set()
    families = Counter()
    for i in range(16):
        activity = ("calm", "moving")[i % 2]
        valid = [r for r in candidates if r["activity"] == activity and
                 r["actor"] not in actors and r["group"] not in groups]
        check(valid, "insufficient held-out standing subjects")
        r = min(valid, key=lambda x: (x["base_train_actor"], families[x["family"]],
                                       token("standing-v1:"+x["id"])))
        actors.add(r["actor"])
        groups.add(r["group"])
        families[r["family"]] += 1
        chosen.append(dict(r, prefix=f"S{i+1:02d}"))
    return chosen


def build(verify=False):
    check(load_json(DATA/"build_audit.json")["geometry_model_sha256"] == RIG_SHA256,
          "wrong HumanML272 version")
    study, display = rigs()
    groups, actors, sources = excluded()
    rows = mapping(DATA)
    train = {token(r["source_group"]) for r in rows if r["split"] == "train"}
    people = {actor(r) for r in rows if r["split"] == "train"}
    table = {s: set((DATA/(s+".txt")).read_text().split()) for s in ("val", "test", "train")}
    valid, arrays = [], {}
    for r in rows:
        sid, split = r["id"], r["split"]
        g, a, n = token(r["source_group"]), actor(r), int(r["frames"])
        if (split not in ("val", "test") or r["mirrored"].lower() != "false" or n < 60
                or float(r["fps"]) != 30. or g in train or g in groups or a in actors):
            continue
        check(sid in table[split] and sid not in table["train"] and sid.isdigit(), "split drift")
        f = DATA/"new_joint_vecs"/(sid+".npy")
        x = np.load(f, allow_pickle=False, mmap_mode="r")
        check(x.shape == (n, 272), "length mismatch")
        raw = x[-20:]
        result = candidate(raw, study, display)
        if result is None:
            continue
        hy, audit = result
        arrays[sid] = hy
        valid.append(dict(id=sid, group=g, actor=a, family=r["source"].split("/")[0],
                          split=split, base_train_actor=a in people, start=n-20, end=n,
                          file=sha256(f), source=fingerprint(raw), history=fingerprint(hy), **audit))
    selected = select(valid)
    target = root()/"histories.npz"
    if not verify:
        with target.open("xb") as fp:
            np.savez(fp, **{r["prefix"]: arrays[r["id"]] for r in selected})
    actual = read_npz(target)
    check(len(actual) == len(set(r["history"] for r in selected)) == 16 and
          all(np.array_equal(actual[r["prefix"]], arrays[r["id"]]) for r in selected), "history drift")
    result = dict(eligible=len(valid), folders=len({r["actor"] for r in valid}),
                  rows=selected, fps=30, h=20, split="evaluation_only", scope="noncommercial_research",
                  index=sha256(DATA/"mapping.csv"), manifests=sources, histories=sha256(target),
                  methods=code("histories", "paths"))
    record(root()/"histories.json", result, verify)
    print("STANDING", result["eligible"], result["folders"], len(selected),
          dict(Counter(r["family"] for r in selected)),
          dict(Counter(r["split"] for r in selected)), sum(r["base_train_actor"] for r in selected))


def read():
    doc = load_json(root()/"histories.json")
    p = root()/"histories.npz"
    check(doc["histories"] == sha256(p) and doc["methods"] == code("histories", "paths"),
          "unrecognized history bank")
    data = read_npz(p)
    check(len(doc["rows"]) == len(data) == 16 and all(
          fingerprint(data[r["prefix"]]) == r["history"] for r in doc["rows"]), "history content")
    return doc["rows"], data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    build(p.parse_args().verify)
