"""Research-only AMASS delta. No writes in the video project or source data roots."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import numpy as np

from round1.benchmark import mapping, actor, token, verify
from round1.codec import (check, check_canonical, sha256, decode272, body, read_npz,
                          rotation_matrix)
from round3.compose import redact, PARTS
from round3.protocol import CB, DATA, PACK, load_json, write
from round4.prepare import PARENT
from round5.clean import digest
from round6.config import output

AUDIT = "7e3c5584c70445e3127ac20c99ab63f957229b2e18a1916b20dd53181fbaa0d9"


def root():
    p = Path(os.environ["T"]).resolve()
    check(p.parent == output().parent and p.name.startswith("round7_"), "separate R7 directory")
    return p


def links():
    check(sha256(PACK/"round3.json") == PARENT, "invalid training archive")
    source = load_json(PACK/"round3.json")
    _, test = verify(DATA, CB/"frozen_v1")
    held = {row[k] for row in test for k in ("group","actor")}
    check(len(held) == 16 and sorted(held) == source["held"], "wrong held groups")
    old = set()
    for row in source["records"]:
        check(not held.intersection([row["group"], row["actor"]]) and row["split"] == "train"
              and row["license_scope"] == "noncommercial_research", "bad prior split")
        old.add(row["group"])
    return source, held, old


def candidates(path, old, held):
    check(sha256(path) == AUDIT, "wrong read-only candidate index")
    table = mapping(DATA)
    ban = {token(r["source_group"]) for r in table if r["split"] != "train"}
    ids = {r["id"]:r for r in table}
    allowed = defaultdict(list)
    excluded = Counter()
    with path.open() as f:
        for record in map(json.loads, f):
            if record["db"] != "am" or not record["valid"]:
                continue
            row = ids[record["key"]]
            key = token(row["source_group"])
            check(row["source_group"] == record["group"] and row["split"] == "train"
                  and actor(row) == record["actor"] and row["mirrored"].lower() == "false"
                  and row["motion_path"] == record["motion_path"] and float(row["fps"]) == 30.,
                  "AMASS identity")
            if key in old | held | ban or actor(row) in held or record.get("overlap"):
                excluded["prior_or_excluded"] += 1
                continue
            actions = {v["action"] for v in record["valid"]}
            if len(actions) != 1:
                excluded["ambiguous"] += 1
                continue
            # Choose by usable duration and start, never by amplitude or repetition.
            for v in record["valid"]:
                check(v["support"] == [False,False] and v["kind"] == "local", "support")
                allowed[key].append((row, record, v))
    return allowed, excluded


def build(index):
    base, held, old = links()
    choices, excluded = candidates(index, old, held)
    dst = root()/"supplement"
    dst.mkdir(exist_ok=False)
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    check(sha256(PACK/"rest.npy") == base["rest_sha256"], "different rest")
    rows = []
    for group, items in sorted(choices.items()):
        row, origin, w = min(items, key=lambda u: (u[2]["start"]-u[2]["end"], u[2]["start"], u[0]["id"]))
        p = DATA/row["motion_path"]
        check(sha256(p) == origin["meta"]["raw_sha256"], "changed raw file")
        c = decode272(np.load(p, allow_pickle=False), rest)
        a,b = w["start"], w["end"]
        check(0 <= a < b <= len(c["joints"]) and b-a >= 35, "bad crop")
        check(np.linalg.norm(c["position_residual"],axis=-1).mean() < .001, "native FK residual")
        crop = body(c["pose_mats"][a:b], c["transl"][a:b], rest)
        check_canonical(crop)
        label = w["action"]
        parts = (["head"] if label in ("nod","shake") else ["left_arm"] if label.endswith("_l")
                 else ["right_arm"] if label.endswith("_r") else ["left_arm","right_arm"])
        joints = sorted(i for part in parts for i in PARTS[part])
        q = crop["pose_mats"][:,joints]
        check(rotation_matrix(q), "not SO(3)")
        local = redact(dict(joint_ids=joints, pose_mats=q), parts)["hy"][:,75:135]
        dest = dst/("am_"+row["id"]+".npy")
        with dest.open("xb") as f:
            np.save(f, local, allow_pickle=False)
        rows.append(dict(id=dest.stem, dataset="AMASS/272v2", split="train", source_id=row["id"],
              group=group, actor=actor(row), raw_sha256=sha256(p), text_sha256=sha256(DATA/row["text_path"]),
              action=label, frames=b-a, segment=[a,b], parts=parts, fps=30, support=w["support"],
              scope="noncommercial_research/local_only", sha256=sha256(dest),
              min_det=float(np.linalg.det(q).min()), max_det=float(np.linalg.det(q).max())))
    check(len(rows) == len({r["group"] for r in rows}) > 0 and
          not held.intersection({r[k] for r in rows for k in ("group","actor")}), "overlap")
    info = dict(rows=len(rows), groups=len(choices), actor_dirs=len({r["actor"] for r in rows}),
                seconds=sum(v["frames"] for v in rows)/30., by_action=dict(Counter(r["action"] for r in rows)),
                min_det=min(v["min_det"] for v in rows), max_det=max(v["max_det"] for v in rows),
                held_groups=8, held_actors=8, overlaps=0, excluded=dict(excluded))
    write(dst/"manifest.json", dict(source=AUDIT, parent=PARENT, checked=info, rows=rows,
                                   digest=digest(rows), code=sha256(Path(__file__))))
    print("SUPPLEMENT", info, sha256(dst/"manifest.json"))


if __name__ == "__main__":
    import sys
    build(Path(sys.argv[1]))
