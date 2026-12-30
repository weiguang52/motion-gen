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
from .reproduction import stability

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
    extra = dict(stability=stability(sets["primary"], results))
    if waves:
        check(all(m in waves["primary"] and m in halves and m in contact for m in models),
              "incomplete diagnostic coverage")
        extra["contact"] = {m: contact[m]["primary"] for m in models}
        extra["halves"] = {m: sum(v["both"] for v in halves[m].values()) for m in models}

    def diagnostic(path):
        info = load_json(path)
        check(info["protocol"] == stats["protocol"]
              and info["adapter"] == load_json(OUT/"predictions/pilot/primary/complete.json")["adapter"],
              "different pilot weights or protocol")
        return info

    wording = OUT/"pilot_wording.json"
    if wording.is_file() and "pilot" in models:
        extra["wording"] = diagnostic(wording)["counts"]
    timing = OUT/"pilot_latency.json"
    if timing.is_file() and "pilot" in models:
        extra["timing"] = diagnostic(timing)["summary"]
    controls = OUT/"ablations/pilot/summary.json"
    if controls.is_file() and "pilot" in models:
        extra["controls"] = diagnostic(controls)["results"]
    if "repeat" in models and (OUT/"ablations/extend-focus/summary.json").is_file():
        extra["focus_controls"] = {}
        for key in ("extend", "repeat"):
            info = load_json(OUT/"ablations"/(key+"-focus")/"summary.json")
            check(info["protocol"] == stats["protocol"] and key == info["mode"] and
                  info["adapter"] == load_json(OUT/"predictions"/key/"primary/complete.json")["adapter"]
                  and set(info["results"]) == {"ungated", "no_teacher"}, "wrong contrast")
            extra["focus_controls"][key] = info["results"]
    if "controls" in extra and "focus_controls" in extra:
        by_action = {}
        for name in ("pilot", "extend", "repeat"):
            subdir = name if name == "pilot" else name+"-focus"
            source = OUT/"ablations"/subdir/"no_teacher.json"
            before = results[name]["primary"]
            after = load_json(source)
            selected = [r for r in sets["primary"] if r["condition"] == "express"]
            check({r["case_id"] for r in selected} == set(after), "different ablation cohort")
            values = {}
            for k in stats["metrics"][name]["action"]:
                ids = [r["case_id"] for r in selected if r["action"] == k]
                check(len(ids) == 20, "invalid ablation subgroup")
                values[k] = [sum(a[i]["continuous_success"] for i in ids) for a in (before, after)]
            expected = (extra["controls"] if name == "pilot" else extra["focus_controls"][name])
            check([sum(p[i] for p in values.values()) for i in (1, 0)] ==
                  expected["no_teacher"]["counts"]["express"]["continuous_success"][:2],
                  "ablation total mismatch")
            by_action[name] = values
        extra["teacher_by_action"] = by_action
    split = OUT/"pilot_split.json"
    if split.is_file() and "pilot" in models:
        info = diagnostic(split)
        check(info["frozen"] == sha256(OUT/"evaluation/pilot/scores.json"), "pilot replay changed")
        extra["split"] = info["summary"]
    if "repeat" in models and (OUT/"extend_support.json").is_file():
        support = {}
        first = None
        for key in ("extend", "repeat"):
            diag = load_json(OUT/(key+"_support.json"))
            check(diag["mode"] == key and diag["order"] == stats["training"][key]["order"]
                  and (first is None or diag["by_record"] == first), "wrong training log")
            first = diag["by_record"]
            support[key] = diag["summary"]
        extra["support"] = support
    if "repeat" in models and (OUT/"extend_drift.json").is_file():
        extra["drift"] = {}
        for key in ("extend", "repeat"):
            info = load_json(OUT/(key+"_drift.json"))
            check(info["mode"] == key and info["protocol"] == stats["protocol"] and
                  all(info["adapters"][m] ==
                      load_json(OUT/"predictions"/m/"primary/complete.json")["adapter"]
                      for m in ("pilot", key)), "drift evidence mismatch")
            extra["drift"][key] = info["change_from_pilot"]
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
