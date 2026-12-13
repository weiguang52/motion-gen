"""Private inventory for #10. Native data remains read-only, with pinned conversion code."""
import os
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from round1.benchmark import actor, token
from round1.codec import check, check_canonical, sha256
from round3.protocol import DATA, PACK, load_json, write
from round8.data import lineage, root as eighth
from round9.data import native, root as ninth

VIDEO = Path("/home/cxm2/data/tw_video_pipline")
INDEX = VIDEO / "outputs/round3_issue1_20261212"
BASE = VIDEO.parent / "dataset/BONES-SEED/soma_uniform_product_filtered"
DIGEST = {
    "soma_bvh": "f48c723eb37c81ca6341f9d2ba10ece61590ae875f08bbd167e2e4aab121f6ec",
    "native_motion": "dcc8e638d7c95bd345ba2123563ea119fdc275526d90acf9ee7e16b423339759",
    "raw_motion_export": "288c5ca81bbc6baccde0cc85ad694314cc4879527df9058edfe7c53ce5116caa",
}
BONES_INDEX = "0eafd6e248955573972ffac6e5458dbafaad41211ac88348d1bf9a45b2b153df"
DENY = re.compile(
    r"\b(?:stool|ground|floor|chair|desk|table|wall|sofa|bench|kneel|squat|chair|sit(?:s|ting)?|"
    r"crouch|danc\w*|flap\w*|kick\w*|punch\w*|swim\w*|bat|sword|gun|wings?|wipe\w*|"
    r"clean\w*|window|flag|ball|racket|guitar|bird|monkey|weight[s]?|wand|stick|rope)\b"
)
LABEL = {
    "point": re.compile(r"\bpoint(?:s|ing|ed)?\b|\b(?:one|the|right|left|their) arm (?:straight )?out to (?:the )?side"),
    "wave": re.compile(r"\b(?:wav(?:e[sd]?|ing)|waiv(?:e[sd]?|ing)|greet\w*|farewell|hello|good ?bye)\b|"
                       r"(?:hands?|arms?) (?:from )?(?:side to side|back and forth)"),
    "clap": re.compile(r"\b(?:clap[s]?|clapp\w+|applau\w+)\b"),
}
# Candidate tags, NEVER used at inference. Crowd cheering alone does not
# qualify a wrist; each retained local track must have full kinematic evidence.
TAKES = {
    "wave": r"wave_R|wave_two_hands_R_opt_[12]|casual_greeting_R|street_taxi_wave|crowd_cheer|cheering_stadium|wave_right_hand_.*|walk_180_wave_.*",
    "point": r"point_dir_horizontal_.*|point_laugh_head_arm_[0-9]+_R|present_(?:left|right)_R",
    "clap": r"clap_enthusiastic|clap_forced|bravo_R",
}


def root():
    d = Path(os.environ["J"]).resolve()
    check(d.parent == ninth().parent and d.name.startswith("round10_"), "isolated output required")
    return d


@lru_cache(None)
def converters():
    base = VIDEO / "server_side"
    for k, h in DIGEST.items():
        check(sha256(base / (k + ".py")) == h, "changed read-only converter")
    sys.path.insert(0, str(base))
    try:
        import soma_bvh, native_motion, raw_motion_export
        for mod in (soma_bvh, native_motion, raw_motion_export):
            check(Path(mod.__file__).resolve().parent == base, "wrong converter module")
        return soma_bvh, native_motion
    finally:
        sys.path.pop(0)


def canonical(row, rest):
    path = Path(row["path"])
    if row["db"] == "am":
        check(path == DATA / row["motion_path"], "incorrect native path")
        c = native(row, rest)
        error = float(np.max(np.linalg.norm(c["position_residual"], axis=2)) * 1000)
        check(error < 1.0 and len(c["joints"]) == int(row["frames"]), "272 reconstruction")
        audit = dict(fk_max_mm=error, clock="272v2_30")
    else:
        check(row["db"] == "bo" and path.resolve().is_relative_to(BASE.resolve()), "wrong source")
        importer, nm = converters()
        motion = importer.read_bvh(path)
        check(motion.length == int(row["frames"]) and motion.fps == 120, "bad SOMA clock")
        raw, a = importer.retarget(motion, rest)
        c = nm.canonicalize(raw, rest)
        fk = nm.check_pair(raw, c)
        ix = np.asarray(c["source_frame_index"])
        check(fk < .1 and np.allclose(ix, np.arange(0, motion.length, 4), rtol=0, atol=1.e-6),
              "bad canonical timeline")
        check(a["limb_max_deg"] < .01 and a["wrist_p95_mm"] < 100 and a["mean_scaled_xyz_mm"] < 75,
              "SOMA source deviation")
        audit = dict(fk_max_mm=float(fk), clock="SOMA_120_to_30", wrist_p95_mm=float(a["wrist_p95_mm"]),
                     mean_scaled_mm=float(a["mean_scaled_xyz_mm"]), limb_max_deg=float(a["limb_max_deg"]))
    check_canonical(c)
    check(np.allclose(c["rest_joints"], rest, rtol=0, atol=1.e-6), "rest mismatch")
    return c, audit


def sources():
    held, prior, index = lineage()
    prior.update(r["group"] for r in load_json(eighth() / "delta/manifest.json")["rows"])
    old = {r["group"]: r["key"] for r in load_json(ninth() / "short/manifest.json")["rows"]}
    out, stats = [], Counter()
    for r in index.values():
        if r["mirrored"].lower() != "false" or r["split"] != "train" or float(r["fps"]) != 30.:
            continue
        g, a = token(r["source_group"]), actor(r)
        if {g, a} & held or g in prior:
            continue
        stats["am_eligible"] += 1
        label = DATA / r["text_path"]
        text = " ".join(l.split("#")[0].lower() for l in label.read_text().splitlines())
        hints = [k for k, pat in LABEL.items() if pat.search(text)]
        if g in old:
            # Original labels and exact crops are verified separately via R9 screen().
            continue
        if DENY.search(text):
            continue
        # Inspect unlabelled training-side tracks too. Unlabelled hits require review.
        unlabeled = not hints
        if unlabeled:
            hints = ["point", "wave"]
        out.append(dict(unlabeled=unlabeled, db="am", key=r["id"], path=str(DATA / r["motion_path"]), frames=int(r["frames"]),
                        motion_path=r["motion_path"], label=sha256(label), group=g, actor=a,
                        hints=hints, text=text, subset=r["source"].split("/")[0]))
    base = INDEX / "bones_index.json"
    check(sha256(base) == BONES_INDEX, "different nonmirror SOMA inventory")
    for r in load_json(base):
        stats["bo_nonmirror"] += 1
        uid = r["actor_uid"]
        if r["blocked"] or r["content_props"] != "0" or not uid or uid in ("0", "unknown"):
            continue
        hints = [k for k, pat in TAKES.items() if re.fullmatch(pat, r["content_name"])]
        if not hints:
            continue
        g, a = token("bones_seed/" + r["filename"]), token("bones_seed/" + uid)
        if {g, a} & held or g in prior or g in old:
            continue
        raw = BASE / r["move_soma_uniform_path"]
        check(raw.resolve().is_relative_to(BASE.resolve()) and raw.is_file(), "absent SOMA file")
        out.append(dict(db="bo", key=r["filename"], path=str(raw), frames=int(r["move_duration_frames"]),
                        label=BONES_INDEX, group=g, actor=a, hints=hints, text=r["content_natural_desc_1"],
                        take=token(r["take_name"]), subset=r["content_name"]))
    for key in ("ih", "mx"):
        # No cross-project identity claim from a filename or a per-video person number.
        with (INDEX / (key + "_full.jsonl")).open() as f:
            import json
            for line in f:
                item = json.loads(line)
                stats[key + "_tracks"] += 1
                if not item.get("blocked") and any(pat.search(item.get("text", "").lower()) for pat in LABEL.values()):
                    stats[key + "_text_only"] += 1
    return out, stats


def probe(row):
    rest = np.load(PACK / "rest.npy", allow_pickle=False)
    c, a = canonical(row, rest)
    return [row["db"], len(c["joints"]), a]


if __name__ == "__main__":
    rows, summary = sources()
    print("INVENTORY", summary, Counter((r["db"], k) for r in rows for k in r["hints"]), flush=True)
    for db in ("am", "bo"):
        print(probe(next(r for r in rows if r["db"] == db)), flush=True)
