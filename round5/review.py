"""Build a local, offline comparison with separate panels for novel instructions."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from round1.codec import check, decode201, sha256
from round3.protocol import bins, load_json, write
from round3.report import pose
from round4.baselines import datasets
from round4.review import CLIPS, LABELS, TAGS, display
from .clean import digest, project
from .evidence import MODELS, directory, archives
from .extra import CASES, suite
from .stress import LOCK, event

NAMES = {"base": "Lite 原版", "pilot": "R4 双流 2k", "r4_single": "R4 单流 2k",
         "r5_2k": "R5 单流 2k", "r5_4k": "R5 单流 4k"}
GROUPS = [list(MODELS[:3]), list(MODELS[2:])]
EXTRA = list(MODELS[2:])
PROBES = ["右挥手", "左挥手", "明确坐着挥右手", "明确坐着挥左手", "展开双臂",
          "反复摇头", "连续点头", "连续拍手", "不起立，挥右手", "挥右手，不挥左手",
          "挥左手，不挥右手", "保持不动", "起立后站稳", "先挥右手再起立",
          "先起立再挥右手", "不动且不起立"]
PROBE = {key: name for (key, *_), name in zip(CASES, PROBES)}
SHOW = ("continuous_success", "success", "side_ok", "action_ok", "floor", "seam_ok", "warning",
        "below_warn", "above_warn", "high_tail", "seam_deg_s", "terminal_hip_m", "foot_min",
        "foot_max", "both_sides", "wrong_only", "fk_mm", "still", "joint_decision", "wave_in_phase",
        "movement", "y_neg", "middle_frames")


def extra_archives(tag, rows, models):
    check(tag == "extra" and models == EXTRA, "extra model mismatch")
    base = project()/"extra"
    files = {}
    for m in models:
        meta = load_json(base/m/"complete.json")
        ref = load_json(directory(m, "primary")/"complete.json")
        check(meta["holdout"] == LOCK and meta["adapter"] == ref["adapter"]
              and meta["batch"] == 10 and len(meta["files"]) == 16 and meta["per_model"] == 160,
              "extra provenance changed")
        files[m] = meta["files"]
    for i, (h, n, cases) in enumerate(bins(rows, 10)):
        movies = {}
        for m in models:
            path = base/m/f"pack_{i:03d}.npz"
            check(sha256(path) == files[m][path.name], "extra archive changed")
            with np.load(path, allow_pickle=False) as f:
                check(f["ids"].tolist() == [r["case_id"] for r in cases], "wrong case order")
                movies[m] = f["result"]
            check(movies[m].shape == (10, h+n, 201), "wrong extra size")
        yield h, n, cases, movies


def cases(dest, sets, past, models, results, extra):
    dest.mkdir(parents=True, exist_ok=False)
    (dest/"poses").mkdir()
    rows, table, clips = [], [], []
    source = extra_archives if extra else archives
    for tag, items in sets.items():
        for h, n, group, bundle in source(tag, items, models):
            for i, row in enumerate(group):
                cid = row["case_id"]
                key = tag+"_"+cid
                obs = past[row["prefix_id"] or "P01"]
                arr, score = [], {}
                for m in models:
                    x = bundle[m][i]
                    check(not h or np.array_equal(x[:h], obs["hy"]), "missing history")
                    arr.append(pose(decode201(x, obs["rest_joints"])))
                    a = results[m][tag][cid]
                    if extra:
                        compare = event(x, row, obs)
                        check(all(a[k] == compare[k] for k in SHOW if k in compare), "extra score mismatch")
                    record = dict(set_name=tag, case_id=cid, model=m, action=row["action"],
                                  seed=row["seed"], condition=row["condition"], seconds=n/30,
                                  prompt=row["prompt"])
                    for field, value in a.items():
                        if isinstance(value, dict):
                            record.update({field+"_"+k: v for k, v in value.items()})
                        else:
                            record[field] = value
                    table.append(record)
                    score[m] = {k: a[k] for k in SHOW if k in a}
                scale = display(dest, key, arr)
                rows.append(dict(key=key, set=tag, id=cid, h=h, n=n, scale=scale, seed=row["seed"],
                                 action=row["action"], prompt=row["prompt"], kind=row["condition"],
                                 scores=score, prefix=row["prefix_id"], probe=row.get("probe")))
        if not extra:
            clips.extend(tag+"_"+cid for cid in CLIPS[tag])
        else:
            clips.extend(f"extra_X{i:02d}-{key}-11" for i in (1, 2) for key in PROBE)
        print("viewer", tag, len(rows), flush=True)
    keys = [r["key"] for r in rows]
    check(len(keys) == len(set(keys)) == (160 if extra else 1560) and set(clips) <= set(keys)
          and len(clips) == len(set(clips)) and len(table) == len(rows)*len(models), "bad catalogue")
    check(set(r["action"] for r in rows) <= set(LABELS), "missing label")
    with (dest/"automatic_scores.csv").open("x", encoding="utf-8-sig", newline="") as f:
        csvout = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for v in table for k in v)))
        csvout.writeheader()
        csvout.writerows(table)
    return rows, clips


def finish(dest, rows, clips, models, summary, extra):
    tags = {"extra": "独立补测"} if extra else TAGS
    groups = [EXTRA] if extra else GROUPS
    info = dict(models=models, names=NAMES, groups=groups, rows=rows, clips=clips, tags=tags,
                extra=extra, probes=PROBE, labels=LABELS, summary=summary)
    # This appendix follows the first 2k readout. It is not a pre-selected cohort.
    info["failures"] = [] if extra else sorted(r["key"] for r in rows if r["set"] == "primary"
                         and r["action"] in ("clap", "stand") and r["kind"] in ("express", "rise")
                         and not r["scores"]["r5_2k"]["continuous_success"])
    write(dest/"summary.json", summary)
    web = Path(__file__).with_name("web")
    for name in ("index.html", "review.js", "report.js", "panel.css"):
        shutil.copyfile(web/name, dest/name)
    shutil.copyfile(web.parent.parent/"round4/web/review.css", dest/"review.css")
    (dest/"speed.js").write_text("window.SPEED=null;\n", encoding="utf8")
    js = json.dumps(info, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (dest/"catalog.js").write_text("window.REVIEW="+js+";\n", encoding="utf8")
    print("VIEWER", len(rows), len(clips), models, flush=True)


def extras(dest):
    rows, past, manifest = suite()
    check(manifest == load_json(project()/"extra_frozen.json") and manifest["checksum"] == LOCK,
          "holdout changed")
    audits = {m: load_json(project()/"extra"/m/"audit.json") for m in EXTRA}
    scores = {m: dict(extra=a["raw"]) for m, a in audits.items()}
    stats = {m: a["scores"] for m, a in audits.items()}
    check(audits["r5_2k"]["parser"] == audits["r5_4k"]["parser"], "wrong parser")
    items, clips = cases(dest, {"extra": rows}, past, EXTRA, scores, True)
    for m in EXTRA:
        for label in PROBE:
            group = [r["scores"][m] for r in items if r["probe"] == label]
            check(len(group) == 10 and all(sum(int(x[k]) for x in group) == v
                  for k, v in stats[m][label].items()), "wrong extra decision")
    summary = dict(metrics=stats, parser=audits["r5_4k"]["parser"], protocol=LOCK,
                   scores_sha256=digest(scores), provenance=manifest["provenance"])
    finish(dest, items, clips, EXTRA, summary, True)
    return stats


def pack(dest):
    folder = project()/"evaluation/all"
    stats = load_json(folder/"summary.json")
    check(sha256(folder/"scores.json") == stats["scores_sha256"], "score file changed")
    scores = load_json(folder/"scores.json")
    check(list(NAMES) == list(MODELS) and set(NAMES) == set(scores), "model list")
    sets, past = datasets()
    rows, clips = cases(dest, sets, past, list(MODELS), scores, False)
    stats["additional"] = extras(dest/"extra")
    form = load_json(project()/"motion_checks.json")
    check(form["scores_sha256"] == stats["scores_sha256"], "wrong clap report")
    stats["form"] = form["report"]
    stats["audit"] = load_json(project()/"training_audit.json")
    stats["diagnostics"] = load_json(project()/"diagnostics.json")
    check(stats["diagnostics"]["scores_sha256"] == stats["scores_sha256"], "diagnostic source drift")
    stats["isolated"] = {}
    for m in MODELS[-2:]:
        ab = load_json(project()/(m+"_isolate.json"))
        check(ab["adapter"] == load_json(directory(m, "primary")/"complete.json")["adapter"],
              "wrong ablation")
        stats["isolated"][m] = {k: v["counts"] for k, v in ab["outcomes"].items()}
    finish(dest, rows, clips, list(MODELS), stats, False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("destination", type=Path)
    pack(cli.parse_args().destination)
