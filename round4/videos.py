"""Pre-selected synchronous front/side MP4s from the same quantized display as the viewer."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess

import cv2
import numpy as np

from round1.codec import check, sha256

WIDTH, HEIGHT = 1440, 880
DARK, GRAY, TEAL = (60, 46, 23), (111, 96, 75), (95, 104, 0)
BG, WHITE = (247, 248, 244), (255, 255, 255)
COLOR = [(100, 84, 63), (180, 119, 20), (31, 99, 222)]
NAMES = dict(base="Lite original", round3="Round 3   /   2k", pilot="Round 4   /   2k",
             extend="Round 4   /   10k A", repeat="Round 4   /   10k B")
LINKS = [([0, 1, 4, 7, 10], 1), ([0, 2, 5, 8, 11], 2), ([0, 3, 6, 9, 12, 15, 23], 0),
         ([9, 13, 16, 18, 20], 1), ([9, 14, 17, 19, 21], 2)]
PAIRS = [(a, b, k) for chain, k in LINKS for a, b in zip(chain[:-1], chain[1:])]


def catalog(dest):
    raw = (dest/"catalog.js").read_text(encoding="utf-8")
    check(raw.startswith("window.REVIEW="), "invalid catalog")
    return json.loads(raw.split("=", 1)[1].strip()[:-1])


def load_pose(dest, r, models):
    raw = (dest/"poses"/(r["key"]+".js")).read_text(encoding="utf-8")
    key, scale, payload = json.loads(raw.split("(", 1)[1].rsplit(")", 1)[0])
    check(key == r["key"] and scale == r["scale"], "wrong display record")
    x = np.frombuffer(base64.b64decode(payload, validate=True), dtype="<i2")
    return x.reshape(len(models), r["h"]+r["n"], 24, 3).astype(float)/scale


def line(img, a, b, color, width=1):
    cv2.line(img, a, b, color, width, cv2.LINE_AA)


def text(img, msg, x, y, size=.55, color=DARK, width=1, center=False):
    if center:
        x -= cv2.getTextSize(msg, cv2.FONT_HERSHEY_SIMPLEX, size, width)[0][0]//2
    cv2.putText(img, msg, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, width, cv2.LINE_AA)


def plot(img, j, angle):
    cs, sn = np.cos(angle), np.sin(angle)
    cx, cz = j[0, [0, 2]]

    def project(x, y, z):
        x -= cx
        z -= cz
        return (int(img.shape[1]//2+140*(cs*x-sn*z)), int(282-140*y+18*(sn*x+cs*z)))

    for k in range(-9, 10):
        v = .25*k
        x, z = round(cx*4)*.25, round(cz*4)*.25
        line(img, project(x+v, 0, z-2.3), project(x+v, 0, z+2.3), (235, 233, 224))
        line(img, project(x-2.3, 0, z+v), project(x+2.3, 0, z+v), (235, 233, 224))
    pts = [project(*q) for q in j]
    depth = j[:, 0]*sn+j[:, 2]*cs
    for a, b, k in sorted(PAIRS, key=lambda edge: depth[edge[0]]+depth[edge[1]]):
        line(img, pts[a], pts[b], WHITE, 7)
        line(img, pts[a], pts[b], COLOR[k], 5)
        if b < 22:
            cv2.circle(img, pts[b], 6 if b >= 20 else 3, COLOR[k], -1, cv2.LINE_AA)
    cv2.circle(img, pts[0], 6, COLOR[0], -1, cv2.LINE_AA)
    cv2.circle(img, pts[15], 12, DARK, -1, cv2.LINE_AA)
    line(img, pts[15], pts[22], (44, 168, 227), 4)
    cv2.circle(img, pts[22], 3, (42, 181, 244), -1, cv2.LINE_AA)


def check_video(path, n):
    proc = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
        "stream=nb_read_frames,width,height,codec_name,r_frame_rate,pix_fmt", "-of", "json", str(path)])
    info = json.loads(proc)["streams"][0]
    check((info["codec_name"], info["r_frame_rate"], int(info["nb_read_frames"]),
           info["width"], info["height"], info["pix_fmt"]) == ("h264", "30/1", n, WIDTH, HEIGHT, "yuv420p"),
          "invalid video "+path.name)
    return dict(**info, sha256=sha256(path))


def render(dest, row, models, index, names):
    path = dest/"videos"/(str(index)+"_"+row["key"]+".mp4")
    total, history = row["n"]+row["h"], row["h"]
    if path.exists():
        return path.name, check_video(path, total)
    a = load_pose(dest, row, models)[[models.index(m) for m in names]]
    tmp = path.with_suffix(".work.mp4")
    static = np.full((HEIGHT, WIDTH, 3), BG, np.uint8)
    static[:79] = DARK
    title = "T2M  /  04   -   "+row["set"].upper()+"    "+row["id"]+"    "+str(row["n"]//30)+"s"
    text(static, title, 22, 29, .61, WHITE, 2)
    size = min(.65, 1080./cv2.getTextSize(row["prompt"], cv2.FONT_HERSHEY_SIMPLEX, 1., 1)[0][0])
    text(static, row["prompt"], 22, 61, size, WHITE)
    text(static, "BLUE = LEFT", 1130, 29, .5, (255, 215, 119))
    text(static, "ORANGE = RIGHT", 1258, 29, .5, (112, 180, 255))
    text(static, "30 FPS   /   FK   /   Y UP", 1162, 60, .52, WHITE)
    vec = a[0, max(0, history-1), 16]-a[0, max(0, history-1), 17]
    angle = math.atan2(-vec[2], vec[0])
    w = WIDTH//len(names)
    for m, name in enumerate(names):
        x = m*w
        text(static, NAMES[name], x+w//2, 112, .70, TEAL if name == "pilot" else DARK, 2, True)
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
                text(frame, f"Pelvis {a[m,t,0,1]*100:.1f} cm    /    Foot min {lowest:.1f} cm",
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
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(render, dest, rows[c], data["models"], i, g)
                for i, g in enumerate(data["groups"]) for c in data["clips"]]
        results = dict(j.result() for j in jobs)
    check(len(results) == len(jobs), "missing video")
    (dest/"videos"/"verified.json").write_text(json.dumps(results, indent=2), encoding="utf8")
    print("VERIFIED", len(results), sum(int(r["nb_read_frames"]) for r in results.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    run(parser.parse_args().destination)
