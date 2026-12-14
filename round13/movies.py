"""Use the same raw display projections and clock for both sides of each A/B pair."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import subprocess
from time import monotonic

import cv2
import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round11.films import verify_video
from round12.movies import (WIDTH, HEIGHT, families, banner, paint, parse, bounds, pixel_frame,
                            basic, stroke, AQUA, GRAY, RIGHT)
from round12.paths import code as old_code
from round12.tracks import load_clip, STRIDE
from .tracks import ORDER, source
from .paths import root, code, ROLES

LABEL = ("R11  A", "R13  A", "R11  B", "R13  B")


@lru_cache(None)
def index(role):
    out = source(role)
    d = load_json(out/"index.json")
    method = code if role in ROLES else old_code
    check(d["role"]==role and d["method"]==method("tracks") and
          d["scores"]==sha256(out.parent.parent/("scores_"+role+".json")), "stale projection")
    return d["index"]


def clip(role, key):
    return load_clip(source(role)/(key+".bin"), index(role)[key])


def read(key):
    if key.startswith("W"):
        role = ORDER[int(key[1])]
        keys = ["C"+key[3:]+"_"+str(i) for i in range(4)]
        stacks = [clip(role, k) for k in keys]
        labels = [LABEL[int(key[1])]+"    /    T"+str(i+1) for i in range(4)]
        rows = families()[keys[0]]
        hashes = [index(role)[k]["sha"] for k in keys]
    else:
        stacks = [clip(role, key) for role in ORDER]
        rows = families()[key]
        labels = LABEL
        hashes = [index(role)[key]["sha"] for role in ORDER]
    raw = np.stack(stacks)
    check(np.array_equal(raw[:, :20], np.repeat(raw[:1, :20], 4, axis=0)), "initial histories differ")
    check(raw.shape == (4, 20+sum(x["n"] for x in rows), STRIDE), "unpaired timelines")
    return raw, rows, labels, hashes


def shorts():
    # Prespecified paired history and both duration settings for each trained seed.
    return [f"W{i}_{p}_{d}_{n}" for i in (1, 3) for p, d, n in
            (("01", 0, 0), ("02", 1, 0), ("09", 0, 1), ("14", 1, 1))]


def plumb(panel, points, pose, raw):
    # A screen-space reference (fixed camera), never used for numeric scoring.
    if pose not in (2, 3):
        return
    for side in (0,1):
        column = int(points[side, 0, 0])
        for u in range(68, min(int(points[side, 0, 1])+16, 334), 9):
            stroke(panel, (column,u), (column,u+4), (128,166,164))
    dy = 100*(raw[16, 0]-raw[17, 0])
    basic(panel, f"dH {dy:+5.1f} cm", (123,25), GRAY, size=.44)


def sequence(key):
    raw, rows, labels, hashes = read(key)
    p, lows, polys, turn, speed, pose, flags = parse(raw)
    box = bounds(p, lows)
    dots, shapes, z, floor = pixel_frame(p, polys, box)
    barrier = floor+.05*z
    cuts = np.cumsum([20]+[r["n"] for r in rows])
    backdrops = [banner(rows, labels, key, z, floor, n) for n in range(len(cuts))]
    n = raw.shape[1]
    for t in range(n):
        stage = int(np.searchsorted(cuts, t, side="right"))
        frame = backdrops[stage].copy()
        for i in range(4):
            x, y = 12+711*(i%2), 87+384*(i//2)
            plumb(frame[y:y+377,x:x+704], dots[i,t], pose[i,t], p[i,t])
            paint(frame[y:y+377,x:x+704], dots[i,t], shapes[i,t], p[i,t], lows[i,t],
                  turn[i,t], speed[i,t], pose[i,t], flags[i,t], barrier)
        basic(frame, f"{(t-20)/30:+.2f} s", (24,881), size=.56)
        stroke(frame, (159,875), (1239,875), (210,204,192), 5)
        stroke(frame, (159,875), (159+round(1080*t/(n-1)),875), AQUA, 5)
        for c in cuts[:-1]:
            u = 159+round(1080*c/(n-1))
            stroke(frame, (u,864), (u,886), RIGHT, 2)
        basic(frame, f"{t+1} / {n}    30 fps", (1262,881), size=.49)
        yield frame


def render(key):
    cv2.setNumThreads(1)
    dest = root()/"videos"
    path = dest/(key+".mp4")
    done = dest/(key+".json")
    raw, rows, _, hashes = read(key)
    n = raw.shape[1]
    fields = dict(id=key, inputs=hashes, n=n, method=code("movies", "tracks"))
    if done.exists():
        doc = load_json(done)
        check(doc == dict(fields, sha=sha256(path)), "different movie or inputs")
        return key
    tmp = dest/(key+".working.mp4")
    check(not path.exists(), "unverified previous output")
    cmd = ["ffmpeg", "-nostdin", "-v","error", "-threads","1", "-filter_threads","1", "-f","rawvideo",
           "-pixel_format","yuv420p","-video_size",f"{WIDTH}x{HEIGHT}", "-framerate","30", "-i","pipe:0",
           "-an","-map_metadata","-1","-c:v","libx264","-threads","2","-preset","veryfast","-crf","18",
           "-pix_fmt","yuv420p","-movflags","+faststart","-y",str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for frame in sequence(key):
            proc.stdin.write(cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420))
        proc.stdin.close()
        check(proc.wait() == 0, "encoding failed")
    sha = verify_video(tmp, n, WIDTH, HEIGHT)
    tmp.replace(path)
    write(done, dict(fields, sha=sha))
    return key


def batch(ids, jobs):
    (root()/"videos").mkdir(exist_ok=True)
    tic = monotonic()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i, k in enumerate(pool.map(render, ids)):
            if i < 3 or (i+1)%16 == 0 or i+1 == len(ids):
                print("MP4", i+1, len(ids), k, round(monotonic()-tic, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", type=int, choices=(1,2), default=1)
    p.add_argument("--id", nargs="+")
    p.add_argument("--preview")
    a = p.parse_args()
    if a.preview:
        check(a.preview in shorts() or a.preview in families(), "unknown key")
        cv2.setNumThreads(1)
        for i, img in enumerate(sequence(a.preview)):
            if i in (5, 48, 100, 155, 245, 310):
                check(cv2.imwrite(str(root()/f"test_{a.preview}_{i}.png"),img), "PNG preview")
    else:
        ids = a.id or (shorts()+list(families()))
        check(set(ids) <= set(shorts())|set(families()) and len(ids)==len(set(ids)), "bad movie ID")
        batch(ids, a.jobs)
