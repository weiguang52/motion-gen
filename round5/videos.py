"""Preselected, synchronized MP4s and a hash-verified review manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np

from round1.codec import check
from round4.videos import (BG, COLOR, DARK, GRAY, HEIGHT, TEAL, WHITE, WIDTH, catalog, check_video,
                           line, load_pose, plot, text)

NAMES = dict(base="Lite original", pilot="R4 dual   /   2k", r4_single="R4 single   /   2k",
             r5_2k="R5 single   /   2k", r5_4k="R5 single   /   4k")


def render(dest, row, models, index, names, labels=NAMES):
    path = dest/"videos"/(str(index)+"_"+row["key"]+".mp4")
    total, history = row["n"]+row["h"], row["h"]
    if path.exists():
        return path.name, check_video(path, total)
    a = load_pose(dest, row, models)[[models.index(m) for m in names]]
    check(np.array_equal(a[:, :history], np.broadcast_to(a[:1, :history], a[:, :history].shape)),
          "different histories in video")
    tmp = path.with_suffix(".work.mp4")
    static = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    static[:79] = DARK
    title = "T2M  /  05   -   "+row["set"].upper()+"    "+row["id"]+"    "+str(row["n"]//30)+"s"
    text(static, title, 22, 29, .61, WHITE, 2)
    size = min(.65, 1080./cv2.getTextSize(row["prompt"], cv2.FONT_HERSHEY_SIMPLEX, 1., 1)[0][0])
    text(static, row["prompt"], 22, 61, size, WHITE)
    text(static, "BLUE = LEFT", 1130, 29, .5, (255, 215, 119))
    text(static, "ORANGE = RIGHT", 1258, 29, .5, (112, 180, 255))
    text(static, "30 FPS   /   FK   /   Y UP", 1162, 60, .52, WHITE)
    vec = a[0, max(0, history-1), 16]-a[0, max(0, history-1), 17]
    angle = math.atan2(-vec[2], vec[0])
    check(len(names) == 3, "need 3 aligned panels")
    w = WIDTH//len(names)
    for m, name in enumerate(names):
        x = m*w
        text(static, labels[name], x+w//2, 112, .70, TEAL if name.startswith("r5_") else DARK, 2, True)
        for v in range(2):
            y = 126+332*v
            static[y:y+326, x+5:x+w-5] = WHITE
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-filter_threads", "1", "-f",
           "rawvideo", "-pixel_format", "bgr24", "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate",
           "30", "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
           "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-y", str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t in range(total):
            frame = static.copy()
            for m in range(len(names)):
                for v in range(2):
                    x, y = m*w, 126+332*v
                    plot(frame[y:y+326, x:x+w], a[m, t], angle+v*math.pi/2)
                    text(frame, "SIDE" if v else "FRONT", x+18, y+24, .44, GRAY)
                lowest = a[m, t, [7, 8, 10, 11], 1].min()*100
                text(frame, f"Hip {a[m,t,0,1]*100:.1f} cm   /   Foot min {lowest:.1f} cm",
                     m*w+w//2, 815, .51, GRAY, 1, True)
            label = "HISTORY" if t < history else "BOUNDARY" if history and t-history < 3 else "OUTPUT"
            color = TEAL if t < history else DARK
            text(frame, f"{label}    {(t-history)/30:+.2f} s", 18, 858, .58, color, 2)
            text(frame, f"{t+1} / {total}", 1306, 858, .54, GRAY)
            line(frame, (315, 853), (1285, 853), (224, 227, 216), 6)
            line(frame, (315, 853), (315+int(970*t/(total-1)), 853), color, 6)
            if history:
                cut = 315+int(970*history/(total-1))
                line(frame, (cut, 839), (cut, 866), COLOR[2], 3)
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        check(proc.wait() == 0, "ffmpeg error")
    info = check_video(tmp, total)
    tmp.replace(path)
    return path.name, info


def run(dest):
    cv2.setNumThreads(1)
    data = catalog(dest)
    (dest/"videos").mkdir(exist_ok=True)
    rows = {r["key"]: r for r in data["rows"]}
    clips = {i: list(data["clips"]) for i in range(len(data["groups"]))}
    if not data["extra"]:
        clips[1].extend(k for k in data["failures"] if k not in data["clips"])
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(render, dest, rows[c], data["models"], i, g)
                for i, g in enumerate(data["groups"]) for c in clips[i]]
        results = {}
        for i, job in enumerate(jobs):
            name, info = job.result()
            results[name] = info
            if (i+1) % 10 == 0:
                print("checked", dest.name, i+1, "/", len(jobs), flush=True)
    check(len(results) == len(jobs), "missing video")
    (dest/"videos"/"verified.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    with (dest/"videos.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(["filename", "selection", "A", "B", "C", "id", "caption", "seed", "history", "frames", "sha256"])
        for i, g in enumerate(data["groups"]):
            for key in clips[i]:
                r = rows[key]
                name = f"{i}_{key}.mp4"
                out.writerow(["videos/"+name, "fixed" if key in data["clips"] else "diagnostic",
                              *g, r["id"], r["prompt"], r["seed"], r["h"], r["n"],
                              results[name]["sha256"]])
    print("VERIFIED", len(results), sum(int(r["nb_read_frames"]) for r in results.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    path = parser.parse_args().destination
    run(path)
    run(path/"extra")
