"""Render synchronized H.264 and step-through panels from the same projected NPY motions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from time import monotonic

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round4.videos import PAIRS
from round6.config import output as sixth
from round11.films import verify_video
from .paths import root, code
from .plan import load, CN
from .tracks import ORDER, STRIDE, SCALE, series, load_clip

WIDTH, HEIGHT = 1440, 900
LABEL = ("R11  A", "R11  B", "R6  A", "R6  B")
STAGES = dict(single="站姿单轮", multi="站姿连续表达", down="下降", seated="坐姿表达", up="起立")
# OpenCV BGR colors
INK = (58, 42, 20)
LEFT, RIGHT, AQUA, RED = (203, 117, 24), (28, 107, 209), (116, 117, 4), (55, 58, 192)
COLOR = (INK, LEFT, RIGHT)
WHITE, GRAY, LIGHT = (255, 255, 255), (129, 109, 84), (239, 235, 228)
FONT = "qa/font/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"


@lru_cache(None)
def families():
    return series(load()["rows"])


@lru_cache(None)
def index(role):
    d = load_json(root()/"tracks"/role/"index.json")
    check(d["role"] == role and d["method"] == code("tracks") and
          d["scores"] == sha256(root()/("scores_"+role+".json")), "stale projections")
    return d["index"]


def clip(role, key):
    return load_clip(root()/"tracks"/role/(key+".bin"), index(role)[key])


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
    return [f"W{i}_{p}_{d}_{n}" for i in (0, 1) for p, d, n in
            (("01", 0, 0), ("02", 1, 0), ("09", 0, 1), ("14", 1, 1))]


def parse(data):
    # 24 joints and head markers, in Y/front/side order (mm), hand/foot (0.1 mm),
    # 2 x 4 contours, degrees x10, deg/s x10, support code, three warning bits.
    shape = data.shape[:2]
    check(data.shape[0] == 4 and data.shape[-1] == STRIDE, "invalid video buffer")
    def words(a, b):
        return np.ascontiguousarray(data[:, :, a:b]).view("<i2")
    p = words(0, 144).reshape(*shape, 24, 3).astype("f4")/1000.
    lows = words(144, 148).astype("f4")/10000.
    poly = data[:, :, 148:340].view("i1").reshape(*shape, 2, 4, 12, 2)/(2.*SCALE)
    heading = words(340, 342)[:, :, 0]/10.
    speed = words(342, 344).view("<u2")[:, :, 0]/10.
    return p, lows, poly, heading, speed, data[:, :, 344], data[:, :, 345]


def bounds(p, lows):
    lo = p.min(axis=(0, 1, 2)).astype(float)
    hi = p.max(axis=(0, 1, 2)).astype(float)
    low = min(-.095, float(lows.min())-.08, lo[0]-.075)
    top = max(2.04, hi[0]+.16)
    center = .5*(hi[1:]+lo[1:])
    spread = max(1.65, float((hi[1:]-lo[1:]).max())+.43)
    return dict(bottom=low, top=top, centers=center.tolist(), span=spread)


def pixel_frame(p, poly, box):
    z = min(281./(box["top"]-box["bottom"]), 324./box["span"])
    floor = 53.+box["top"]*z
    c = np.asarray(box["centers"])
    origin = np.array([[182, floor], [526, floor]])
    uv = np.stack([p[..., 1:]-c, -np.broadcast_to(p[..., :1], p[..., 1:].shape)], -1)
    u = uv.transpose(0, 1, 3, 2, 4)*z + origin[:, None, :]
    tips = u[:, :, :, [7,20,8,21], None, :]
    panels = np.rint(tips+poly*z).astype("i4")
    return np.rint(u).astype("i4"), panels, z, int(round(floor))


def stroke(img, a, b, color, width=1):
    cv2.line(img, a, b, color, width, cv2.LINE_AA)


def basic(img, text, pos, color=INK, size=.48, width=1):
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, size, color, width, cv2.LINE_AA)


@lru_cache(None)
def font(n):
    return ImageFont.truetype(str(sixth()/FONT), n)


def banner(rows, labels, key, z, floor, stage):
    img = Image.new("RGB", (WIDTH, HEIGHT), "#edf2f4")
    draw = ImageDraw.Draw(img)
    draw.rectangle((0, 0, WIDTH, 77), "#122c3e")
    active = rows[max(0, stage-1)]
    title = "真实站姿历史" if stage == 0 else CN[active["action"]]
    badge = ("四种说法对照" if key.startswith("W") else
             {"U":"站姿单轮", "M":"连续站姿", "C":"站坐闭环"}[key[0]])
    draw.text((22, 10), f"{badge}    /    {key}    ·    {stage} / {len(rows)}    {title}",
              font=font(24), fill="#ffffff")
    sub = ("T1  sits down on the floor     /     T2  sits on the floor     /     T3  sits down ... remains seated     /     T4  lowers ... to a seated position"
           if key.startswith("W") and stage == 1 else active["text"] if stage else
           "20 observed frames   /   time 0.00 is the first returned frame")
    draw.text((23, 45), sub, font=font(17), fill="#c4d8e5")
    draw.text((1180, 15), "左肢", font=font(17), fill="#81c6ff")
    draw.text((1244, 15), "右肢", font=font(17), fill="#ffb477")
    draw.text((1306, 15), "地面下 5 cm", font=font(17), fill="#ffaca4")
    for i, name in enumerate(labels):
        x, y = 12+711*(i % 2), 87+384*(i//2)
        draw.rounded_rectangle((x, y, x+704, y+377), 12, fill="white")
        draw.text((x+15, y+8), name, font=font(19), fill="#055f59" if name.startswith("R11") else "#34445c")
        draw.text((x+17, y+41), "正面", font=font(15), fill="#748899")
        draw.text((x+363, y+41), "侧面", font=font(15), fill="#748899")
        draw.line((x+352, y+41, x+352, y+335), "#e8edf0")
        draw.text((x+16, y+343), "左手", font=font(17), fill="#196aaf")
        draw.text((x+68, y+343), "右手", font=font(17), fill="#b05614")
    a = np.array(img)[:, :, ::-1].copy()
    for i in range(4):
        x, y = 12+711*(i % 2), 87+384*(i//2)
        base = y+floor
        for side in (0, 1):
            l = x+12+344*side
            r = l+336
            a[base:y+336, l:r] = (246, 249, 249)
            stroke(a, (l,base), (r,base), (163,170,157), 2)
            for height in (.5, 1., 1.5):
                v = round(base-height*z)
                if v > y+60:
                    stroke(a, (l,v), (r,v), LIGHT)
            for k in range(l, r-6, 13):
                line = round(base+.05*z)
                stroke(a, (k,line), (k+6,line), (169,173,221))
    return a


def paint(frame, dots, polys, coords, low, heading, speed, phase, risk, barrier):
    for side in (0,1):
        pts = dots[side]
        depth = coords[:, 2] if not side else -coords[:, 1]
        for i, j, k in sorted(PAIRS, key=lambda t: depth[t[0]]+depth[t[1]]):
            a, b = pts[i], pts[j]
            stroke(frame, a, b, WHITE, 9)
            stroke(frame, a, b, COLOR[k], 5)
            cv2.circle(frame, b, 4, COLOR[k], -1, cv2.LINE_AA)
        cv2.circle(frame, pts[15], 9, INK, -1, cv2.LINE_AA)
        stroke(frame, pts[15], pts[22], (17,167,233), 4)
        cv2.circle(frame, pts[0], 5, AQUA, -1, cv2.LINE_AA)
        for k, shape in enumerate(polys[side]):
            col = RED if shape[:, 1].max() > barrier else COLOR[1+k//2]
            light = tuple(int(.56*u+.44*255) for u in col)
            cv2.fillConvexPoly(frame, shape, light, cv2.LINE_AA)
            cv2.polylines(frame, [shape], True, col, 1, cv2.LINE_AA)
    basic(frame, ("OTHER", "FLOOR", "STAND", "BENT")[phase], (276,25), AQUA if phase else GRAY)
    basic(frame, f"YAW {heading:+5.1f} deg", (381,25), RED if abs(heading)>90 else GRAY)
    basic(frame, f"HIP {100*coords[0,0]:5.1f} cm", (554,25), GRAY)
    basic(frame, f"SHOULDER {speed:6.1f} deg/s", (163,364), RED if risk&4 else INK)
    basic(frame, f"HAND {100*low[0]:5.1f} cm", (395,364), RED if risk&1 else GRAY)
    basic(frame, f"FOOT {100*low[1]:5.1f} cm", (554,364), RED if risk&2 else GRAY)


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
        batch(a.id or (shorts()+list(families())), a.jobs)
