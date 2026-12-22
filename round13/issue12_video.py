"""Make local MP4 review pairs from the exported skeletons. No motion edits."""
from pathlib import Path
import argparse
import json
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from round1.codec import PARENTS, check, decode201, read_npz, sha256
from round3.metrics import yaw
from round6.plane import rot
from round7.sole import Sole, template

W, H, FPS = 1280, 616, 30
INK = (63, 46, 28)
LEFT = (166, 116, 6)
RIGHT = (44, 92, 222)
MINT = (116, 132, 4)
MUTE = (135, 116, 93)
AA = cv2.LINE_AA


def title(canvas, text, x, y, size, color, bold=False):
    font = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    ImageDraw.Draw(canvas).text((x, y), text, fill=color, font=ImageFont.truetype(font, size))


def ink(frame, label, x, y, scale=.52, color=INK, weight=1):
    cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, AA)


def read(folder, row, book, sole):
    cid = row["case_id"]
    path = folder/"motions"/(cid+".npz")
    check(sha256(path) == book[cid]["sha"], "stale clip")
    z = read_npz(path)
    x = np.concatenate((z["past"], z["native"]))
    t = torch.tensor(x[None], dtype=torch.float32)
    trans = t[..., 1]+float(z["rest"][0, 1])-sole.rest[0, 1]
    foot = sole.measure(rot(t), trans)[0][0].numpy()
    body = decode201(x, z["rest"])
    check(np.max(np.abs(body["joints"][20:]-z["joints"])) < 1e-4, "wrong output")
    return body["joints"].astype(float), foot, body["pose_mats"]


def background(row, labels, cols):
    canvas = Image.new("RGB", (W, H), (244, 247, 250))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, W, 74), fill=INK)
    title(canvas, "#12   /   "+row["prefix"]+"     "+row["text"], 20, 13, 21, (255, 255, 255), True)
    title(canvas, "R13     /     20 history + "+str(row["n"])+" generated frames     /     30 fps     /     seed "+str(row["seed"]),
          20, 45, 15, (226, 218, 205))
    for i, (label, color) in enumerate(zip(labels, cols)):
        x = i*640
        draw.rounded_rectangle((x+10, 85, x+630, 543), radius=13, fill=(255, 255, 255))
        title(canvas, label, x+27, 98, 18, color, True)
        for off, view in ((0, "FRONT"), (309, "SIDE")):
            title(canvas, view, x+26+off, 129, 12, MUTE, True)
        draw.line((x+320, 132, x+320, 481), fill=(241, 236, 230))
        for j in (0, 309):
            draw.line((x+23+j, 477, x+305+j, 477), fill=(173, 157, 137), width=2)
        draw.line((x+25, 495, x+613, 495), fill=(232, 225, 218))
    title(canvas, "L  Left", 24, 556, 16, LEFT, True)
    title(canvas, "R  Right", 115, 556, 16, RIGHT, True)
    title(canvas, "Anatomical sides    /    Sole & hip height in cm", 216, 556, 15, MUTE)
    return np.asarray(canvas).copy()


def project(j, a):
    return j[..., 0]*np.cos(a)-j[..., 2]*np.sin(a)


def camera(seq, a):
    xs = np.concatenate([project(j, a).reshape(-1) for j, _, _ in seq])
    mid = (xs.min()+xs.max())/2
    scale = min(265/(np.ptp(xs)+.12), 308/(max(j[..., 1].max() for j, _, _ in seq)+.12))
    return mid, scale


def avatar(frame, j, sole, a, mid, scale, cx):
    xs = project(j, a)
    zs = project(j, a-np.pi/2)
    co = np.stack(((xs-mid)*scale+cx, 477-j[:, 1]*scale), -1)
    pt = np.rint(co).astype(int)
    # Bones from back to front. The two short sole markers use actual
    # skin heights, not a translation of the entire pose to ground.
    for i in np.argsort(zs):
        if not i:
            continue
        p = int(PARENTS[i])
        color = LEFT if i in (1, 4, 7, 10, 13, 16, 18, 20) else (
            RIGHT if i in (2, 5, 8, 11, 14, 17, 19, 21) else INK)
        thick = 5 if i in (1, 2, 3, 4, 5, 6, 7, 8, 9) else 4
        cv2.line(frame, pt[p], pt[i], color, thick, AA)
        cv2.circle(frame, pt[i], 4, color, -1, AA)
        if i in (4, 5, 7, 8, 18, 19, 20, 21):
            cv2.circle(frame, pt[i], 2, (255, 255, 255), -1, AA)
    cv2.circle(frame, pt[15], int(max(6, .088*scale)), INK, -1, AA)
    for k, color in enumerate((LEFT, RIGHT)):
        x = int((pt[7+k, 0]+pt[10+k, 0])/2)
        y = int(round(477-sole[k]*scale))
        cv2.line(frame, (x-6, y), (x+6, y), color, 3, AA)


def frames(row, pair, labels):
    n = row["n"]+20
    check(all(len(j) == n for j, _, _ in pair) and np.array_equal(pair[0][0][:20], pair[1][0][:20]),
          "unpaired history")
    az = np.radians(float(yaw(pair[0][2])[19]))
    views = [az+.11, az-np.pi/2+.1]
    cams = [camera(pair, a) for a in views]
    still = background(row, labels, (INK, MINT))
    for f in range(n):
        frame = still.copy()
        for side, (j, low, _) in enumerate(pair):
            x = side*640
            for c, a in enumerate(views):
                avatar(frame, j[f], low[f], a, *cams[c], x+164+309*c)
            for k, color in enumerate((LEFT, RIGHT)):
                ink(frame, "%s sole %5.1f" % ("LR"[k], 100*low[f, k]), x+28+k*176, 525, .57, color, 1)
            ink(frame, "hip %5.1f" % (100*j[f, 0, 1]), x+458, 525, .57, INK, 1)
        label = "HISTORY" if f < 20 else "GENERATED"
        ink(frame, label, 785, 571, .55, MUTE if f < 20 else MINT, 1)
        ink(frame, "%+.2f s    %03d / %03d" % ((f-20)/30, f+1, n), 987, 571, .51, INK)
        for tick, color in ((n, (231, 226, 220)), (20, (202, 187, 167)), (f+1, MINT)):
            cv2.line(frame, (24, 593), (24+round(1232*tick/n), 593), color, 5, AA)
        edge = 24+round(1232*20/n)
        cv2.line(frame, (edge, 585), (edge, 601), INK, 2, AA)
        yield frame


def video(target, rows, sources, books, labels, sole):
    check(not target.exists(), "new output directory required")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-f", "rawvideo",
           "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-framerate", str(FPS), "-i", "-",
           "-an", "-c:v", "libx264", "-threads", "2", "-crf", "24", "-preset", "medium",
           "-pix_fmt", "yuv420p", "-g", "55", "-movflags", "+faststart", str(target)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
        for r in rows:
            pair = [read(p, r, b, sole) for p, b in zip(sources, books)]
            for frame in frames(r, pair, labels):
                enc.stdin.write(frame.tobytes())
        enc.stdin.close()
        check(enc.wait() == 0, "encode failed")
    count = sum(20+r["n"] for r in rows)
    out = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                                   "-show_entries", "stream=nb_read_frames,r_frame_rate,width,height,codec_name",
                                   "-of", "json", str(target)])
    stream = json.loads(out)["streams"][0]
    check(stream == dict(nb_read_frames=str(count), r_frame_rate="30/1", width=W, height=H,
                         codec_name="h264"), "video validation failed")
    print(target.name, count, target.stat().st_size, flush=True)


def render(a, b, output, group, only):
    output.mkdir(exist_ok=True, parents=True)
    if group == "special":
        paths = [a, b/"special"]
        labels = ["01    Frozen R13 A   /   c77c2a39", ""]
    else:
        paths = [a/"stress", b/"stress"]
        labels = ["01    Experiment A   /   20261213", "02    Experiment B   /   20261214"]
    books = [json.loads((p/"responses.json").read_text())["rows"] for p in paths]
    rows = [r for r in json.loads((b/"design.json").read_text()) if r["case_id"] in books[0]]
    check([r["case_id"] for r in rows] == list(books[0]) == list(books[1]), "different requests")
    sole = Sole(template()).eval()
    for key in dict.fromkeys(r["action"] for r in rows):
        if only and key != only:
            continue
        subset = [r for r in rows if r["action"] == key]
        if group == "special":
            mode = books[1][subset[0]["case_id"]]["route"]["direction"]
            labels[1] = "02    Experiment A   /   "+{0: "STAY", 3: "FREE"}[mode]
        video(output/(key+".mp4"), subset, paths, books, labels, sole)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("left", type=Path)
    args.add_argument("right", type=Path)
    args.add_argument("dest", type=Path)
    args.add_argument("group", choices=("special", "stress"))
    args.add_argument("--only")
    a = args.parse_args()
    render(a.left, a.right, a.dest, a.group, a.only)
