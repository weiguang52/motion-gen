"""4k raw, stock re-grounded, and serialized history-origin export in the same rig."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from round1.codec import check, decode201, sha256
from round3.protocol import load_json, write
from round3.report import pose
from round4.baselines import datasets
from round4.review import display
from .clean import project
from .rig import rebase
from .videos import render

LABELS = {"raw": "Raw graph", "mesh": "Stock mesh floor", "history": "History origin  /  NPY"}
PROBES = ("P01", "P02", "P19", "P35")


def export(dest):
    dest.mkdir(exist_ok=False)
    (dest/"poses").mkdir()
    (dest/"videos").mkdir()
    cv2.setNumThreads(1)
    stock, matched = (project()/k/"r5_4k" for k in ("http", "anchored"))
    saved = load_json(stock/"export-check.json")
    actual = load_json(matched/"serialized.json")
    sets, past = datasets()
    info = []
    for r in sets["primary"]:
        pid, key = r["prefix_id"], r["case_id"]
        if pid not in PROBES or r["seed"] != 11:
            continue
        rig = past[pid]["rest_joints"]
        history = past[pid]["hy"]
        ref, live = stock/"post"/(key+".npz"), matched/"motions"/(key+".npz")
        check(sha256(ref) == saved["hashes"][key] and sha256(live) == actual["sha256"][key],
              "different export samples")
        with np.load(ref, allow_pickle=False) as a, np.load(live, allow_pickle=False) as b:
            adjusted = rebase(b["native"], b["rest"], rig)[0]
            poses = [pose(decode201(np.concatenate([history, x]), rig)) for x in
                     (a["raw"], a["export"], adjusted)]
        uid = "export_"+key
        row = dict(id=key, key=uid, set="export 4k", prompt=r["prompt"], h=20, n=r["future_frames"],
                   scale=display(dest, uid, poses))
        filename, video = render(dest, row, list(LABELS), 0, list(LABELS), labels=LABELS)
        a = saved["results"]["export"][key]
        b = actual["scores"]["normalized"][key]
        item = dict(filename="videos/"+filename, case=key, caption=r["prompt"], seconds=row["n"]/30,
                    frames=int(video["nb_read_frames"]), stock_cm=a["seam_root_m"]*100,
                    anchored_cm=b["seam_root_m"]*100, mesh_cm=actual["mesh"][key]["future_mesh_min_m"]*100,
                    sha256=video["sha256"])
        info.append(item)
        print("EXPORT_VIDEO", key, item["frames"], flush=True)
    check(len(info) == len(PROBES)*3, "wrong export video selection")
    with (dest/"videos.csv").open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(info[0]))
        w.writeheader()
        w.writerows(info)
    write(dest/"clips.json", info)
    print("PLACEMENT_OK", len(info), sum(x["frames"] for x in info), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("dest", type=Path)
    export(cli.parse_args().dest)
