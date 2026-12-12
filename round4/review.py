"""Private, offline viewer. No paths, raw prompts or model outputs are sent over a network."""
import argparse
import base64
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from round1.codec import check, decode201, sha256
from round3.protocol import load_json, write
from round3.report import pose
from .baselines import OUT, datasets
from .evidence import archives

MODELS = {"base": "Lite 原版", "round3": "上轮 2k", "pilot": "本轮 2k",
          "extend": "10k · 种子 A", "repeat": "10k · 种子 B"}
TAGS = {"primary": "原题", "swap": "互换时长", "explicit": "明确留坐"}
LABELS = {
    "wave_r": "挥右手", "wave_l": "挥左手", "point_r": "向右指", "point_l": "向左指",
    "arms": "抱臂", "open": "展开双臂", "nod": "点头", "shake": "摇头", "shrug": "耸肩",
    "clap": "拍手", "still": "坐稳不动", "stand": "起立并站稳", "walk": "向前走",
    "jump": "双脚跳起", "left": "向左转身", "right": "向右转身", "sit": "从站立坐到地上",
    "bow": "弯腰再直起"}
PRESET = (
    "P01-express-211", "P11-express-211", "P01-hold-211", "P11-hold-211",
    "P01-rise-211", "P11-rise-211", "P01-express-11", "P01-hold-11", "P01-rise-11",
    "P02-express-37", "P03-express-83", "P04-express-11", "P05-express-11",
    "P06-express-11", "P07-express-11", "P07-hold-11", "P07-rise-11", "P08-express-11",
    "P09-express-11", "P10-express-11", "P01-rise-83", "P07-rise-127", "P26-express-11",
    "P05-express-37", "P09-express-37", "N-wave_r-90-11", "N-walk-90-11",
    "N-clap-180-11", "N-sit-180-37", "N-bow-90-83",
)
CLIPS = {"primary": PRESET, "swap": PRESET[:6]+PRESET[9:20],
         "explicit": (PRESET[0], PRESET[1], PRESET[10], PRESET[14], PRESET[17], PRESET[19])}


def display(root, key, arrays):
    x = np.asarray(arrays)
    check(np.isfinite(x).all() and x.shape[-2:] == (24, 3), "invalid geometry")
    scale = 1000 if np.max(np.abs(x)) < 32.7 else 100
    q = np.rint(x*scale)
    check(np.max(np.abs(q)) <= 32767, "viewer overflow")
    payload = base64.b64encode(q.astype("<i2").tobytes()).decode("ascii")
    content = json.dumps([key, scale, payload], separators=(",", ":"))
    (root/"poses"/(key+".js")).write_text("loadBody("+content+");\n", encoding="utf8")
    return scale


def pack(label, dest):
    folder = OUT/"evaluation"/label
    stats = load_json(folder/"summary.json")
    check(sha256(folder/"scores.json") == stats["scores_sha256"], "score file changed")
    results = load_json(folder/"scores.json")
    sets, past = datasets()
    models = [k for k in MODELS if k in stats["metrics"]]
    check(set(models) == set(results), "model list")
    dest.mkdir(parents=True, exist_ok=False)
    (dest/"poses").mkdir()
    rows, table, clips = [], [], []
    waves, contact, halves = {}, {}, {}
    for name in ("pilot", "long"):
        w = OUT/(name+"_wave_metrics.json")
        f = OUT/(name+"_contact.json")
        if w.is_file() and f.is_file() and label != "refs":
            diag = load_json(w)
            contact.update(load_json(f))
            halves.update(diag.pop("halves"))
            for tag, info in diag.items():
                waves.setdefault(tag, {}).update(info)
    for tag, items in sets.items():
        for h, n, rr, bundle in archives(tag, items, models):
            for i, row in enumerate(rr):
                cid = row["case_id"]
                key = tag+"_"+cid
                data = past[row["prefix_id"] or "P01"]
                arr, score = [], {}
                for m in models:
                    x = bundle[m][i]
                    check(not h or np.array_equal(x[:h], data["hy"]), "missing history")
                    arr.append(pose(decode201(x, data["rest_joints"])))
                    a = results[m][tag][cid]
                    table.append(dict(set_name=tag, case_id=cid, model=m, action=row["action"],
                                 seed=row["seed"], condition=row["condition"], seconds=n/30,
                                 prompt=row["prompt"], **a))
                    score[m] = {k: a[k] for k in ("continuous_success", "success", "side_ok",
                                "action_ok", "floor", "seam_ok", "warning", "below_warn", "above_warn",
                                "high_tail", "seam_deg_s", "terminal_hip_m", "foot_min", "foot_max",
                                "both_sides", "wrong_only", "fk_mm", "still") if k in a}
                for m in models:
                    wave = waves.get(tag, {}).get(m, {}).get(cid)
                    if wave is not None:
                        check(wave["action"] == row["action"] and wave["n"] == n, "hand mismatch")
                        score[m]["wave"] = wave["wanted"]
                scale = display(dest, key, arr)
                rows.append(dict(key=key, set=tag, id=cid, h=h, n=n, scale=scale, seed=row["seed"],
                            action=row["action"], prompt=row["prompt"], kind=row["condition"],
                            scores=score, prefix=row["prefix_id"]))
        for cid in CLIPS[tag]:
            clips.append(tag+"_"+cid)
        print("viewer", tag, len(rows), flush=True)
    keys = [r["key"] for r in rows]
    check(len(keys) == len(set(keys)) == 1560 and set(clips) <= set(keys)
          and len(clips) == len(set(clips)), "missing cases or video identifiers")
    check(set(r["action"] for r in rows) <= set(LABELS), "missing translation")
    with (dest/"automatic_scores.csv").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for v in table for k in v)))
        writer.writeheader()
        writer.writerows(table)
    extra = {}
    if waves:
        check(all(m in waves["primary"] and m in halves and m in contact for m in models),
              "incomplete diagnostic coverage")
        extra["contact"] = {m: contact[m]["primary"] for m in models}
        extra["halves"] = {m: sum(v["both"] for v in halves[m].values()) for m in models}
    wording = OUT/"pilot_wording.json"
    if wording.is_file():
        extra["wording"] = load_json(wording)["counts"]
    timing = OUT/"pilot_latency.json"
    if timing.is_file():
        extra["timing"] = load_json(timing)["summary"]
    controls = OUT/"ablations/pilot/summary.json"
    if controls.is_file():
        extra["controls"] = load_json(controls)["results"]
    groups = [["base", "round3", "pilot"]] if "pilot" in models else [models]
    if "repeat" in models:
        groups.append(["pilot", "extend", "repeat"])
    data = dict(models=models, names=MODELS, labels=LABELS, rows=rows, clips=clips,
                tags=TAGS, summary=stats, groups=groups, **extra)
    write(dest/"summary.json", dict(**stats, **extra))
    assets = Path(__file__).with_name("web")
    for name in ("index.html", "review.js", "review.css"):
        shutil.copyfile(assets/name, dest/name)
    js = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (dest/"catalog.js").write_text("window.REVIEW="+js+";\n", encoding="utf8")
    print("VIEWER", len(keys), len(table), len(clips), models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label", choices=("pilot", "all", "refs"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    pack(args.label, args.destination)
