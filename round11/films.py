"""Synchronized offline reviews. Only the public projections and movies go in a blind package."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import subprocess

import cv2
import numpy as np

from round1.codec import check, sha256, read_npz, decode201
from round3.metrics import geodesic
from round3.protocol import load_json, write
from round4.baselines import datasets
from round4.videos import text, line
from round5.clean import digest
from round5.rig import rebase
from round7.video import limbs, WHITE, INK, FAINT, BG, AQUA, LIGHT, C
from round8.video import camera, draw
from round8.projections import frame, STRIDE
from round9.video import motion
from .paths import root, SEEDS, tenth, code
from .blind import pairing
from .challenge import frozen
from .measures import archive
from .surface import folder
from .bridge import roster

# Same indices as the reviewer's original page. No filtering on success.
FIXED = (95, 91, 103, 104, 94, 102, 57, 58, 51, 67, 71, 87, 90, 89,
         107, 49, 48, 63, 65, 68, 82, 86, 26, 28)
ROLES = [f"r{v}_{s}" for v in (8, 9, 10, 11) for s in SEEDS]
CN = {"wave_r":"挥右手", "wave_l":"挥左手", "point_r":"向右指", "point_l":"向左指",
      "palms":"双掌合十", "diagonal":"左手斜向上指", "nod":"点头", "shake":"摇头",
      "salute":"右手敬礼", "wipe":"擦汗", "clap":"拍手", "rise":"起立",
      "stand":"起身站立", "open":"张开双臂", "arms":"抱臂", "shrug":"耸肩", "drink":"喝水",
      "overhead":"双手举过头", "hold":"保持坐姿", "still":"保持不动"}


def plan(blind):
    if blind:
        doc = frozen()
        pairs, commitment = pairing(doc)
        rows = {r["case_id"]: r for r in doc["rows"]}
        hidden = {}
        for number, item in pairs.items():
            r = rows[item["case"]]
            seed = item["seed"]
            # 'right' means R11 appears on the right.
            versions = [8, 11] if item["right"] else [11, 8]
            hidden[number] = dict(key=number, line=r["prompt"], title=r["chinese"], hint=r["rubric"],
                frames=r["future_frames"]+20, joins=[20], roles=[f"r{v}_{seed}" for v in versions],
                ids=[r["case_id"]], tag="blind")
        return hidden, commitment
    prev = load_json(tenth()/"review/plan.json")["rows"]
    # Primary and swapped length share IDs. Always bind an ID to its own block.
    menus = roster()
    official = {t: {r["case_id"]: r for r in values} for t, values in menus.items()}
    check(all(len(official[t]) == len(v) for t,v in menus.items()), "duplicate in block")
    chosen = {}
    for index in FIXED:
        r = prev[index-1]
        group = official[r["tag"]]
        check(int(r["key"].split("_")[0]) == index and
              r["prompts"] == [group[k]["prompt"] for k in r["ids"]] and
              r["frames"] == 20+sum(group[k]["future_frames"] for k in r["ids"]), "different prior clip")
        chosen[str(index)] = dict(key=str(index), line=" / ".join(r["prompts"]),
            title=" → ".join(CN.get(k,k) for k in r["actions"]),
            hint="原评审 #"+str(index), frames=r["frames"], joins=r["joins"],
            roles=ROLES, tag=r["tag"], ids=r["ids"], prefix=r["primary"])

    def add(label, tag, cid, title):
        a = official[tag][cid]
        block = [r for r in menus[tag] if r["chain"] == a["chain"]] if "chain" in a else [a]
        joins = np.cumsum([20]+[r["future_frames"] for r in block]).tolist()
        chosen[label] = dict(key=label, line=" / ".join(r["prompt"] for r in block),
            title=" → ".join(CN.get(r["action"],r["action"]) for r in block),
            hint=title, frames=joins[-1], joins=joins[:-1],
            roles=ROLES, tag=tag, ids=[r["case_id"] for r in block], prefix=a["prefix_id"])

    # Additional diagnostic examples, deliberately not a random sample. No OOD access.
    for j, role in enumerate(ROLES[-2:]):
        letter = "AB"[j]
        d = stats_for(role)
        _, tag, cid = max((v["release"], t, k) for t,u in d.items() for k,v in u["all_items"].items())
        if j and tag == chosen["P"]["tag"] and cid in chosen["P"]["ids"]:
            chosen["P"]["hint"] = "R11 两组起势最高值 · 同一链"
        else:
            add("PQ"[j], tag, cid, "R11 "+letter+" 组起势最高值")
        prior = stats_for(ROLES[j+4])
        _, t0, k0 = max((v["release"], t, k) for t,u in prior.items() for k,v in u["all_items"].items())
        add("R"+letter, t0, k0, "R10 "+letter+" 组起势最高值")
        before = prior["crossed"]["items"]
        after = d["crossed"]["items"]
        # Prefer a failed full wave that passed before. Then maximize width loss.
        shown = {k for item in chosen.values() if item["tag"] == "crossed" for k in item["ids"]}
        *_, cid = max((int(not v["full"]), int(bool(before[k]["full"])), int(k not in shown),
                       before[k]["width"]-v["width"], k) for k,v in after.items() if "full" in v)
        add("F"+letter, "crossed", cid, "R11 "+letter+" 组横摆复核")
        doc = load_json(root()/"contact"/(role+".json"))["results"]
        n, cid = max((len(v["hit"]), k) for law in ("palms","wipe","salute","drink")
                     for k,v in doc[law]["cases"].items())
        add("C"+letter, "novel", cid, "R11 "+letter+" 组接触复核 · 相交 "+str(n)+" 帧")
    return chosen, sha256(tenth()/"review/plan.json")


@lru_cache(None)
def ingredients():
    return limbs(), datasets()[1]


@lru_cache(None)
def manifest(role, tag):
    if tag == "blind":
        path = root()/"private"/role
        data = load_json(path/"received.json")
        return path, {k: v["sha256"] for k,v in data["files"].items()}
    return folder(role, tag)/"motions", archive(role, tag)["sha256"]


def load(row):
    parts, histories = ingredients()
    clips = []
    for role in row["roles"]:
        directory, files = manifest(role, row["tag"])
        past = histories[row["prefix"]]["hy"] if "prefix" in row else None
        full = []
        for key in row["ids"]:
            file = directory/(key+".npz")
            check(sha256(file) == files[key], "different media input")
            z = read_npz(file)
            x, rest = z["native"], z["rest"]
            if past is None:
                prefix = z["past"]
            else:
                rig = histories[row["prefix"]]["rest_joints"]
                prefix = rebase(past, rig, rest)[0]
                past = rebase(x[-20:], rest, rig)[0]
            if "past" in z:
                check(np.max(np.abs(z["past"]-prefix)) < 1.e-5, "review history changed")
            if not full:
                full.append(prefix)
            full.append(x)
        y = np.concatenate(full)
        check(len(y) == row["frames"], "frame count")
        clips.append(motion(y, rest, parts, None))
    check(all(np.max(abs(c[0][:20]-clips[0][0][:20])) < 2.e-5 for c in clips), "unpaired views")
    return clips


def verify_video(file, n, width, height):
    out = subprocess.check_output(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name,pix_fmt,r_frame_rate,nb_read_frames",
        "-of", "json", str(file)])
    s = json.loads(out)["streams"][0]
    check((s["width"],s["height"],s["codec_name"],s["pix_fmt"],s["r_frame_rate"],
           int(s["nb_read_frames"])) == (width,height,"h264","yuv420p","30/1",n), "bad stream")
    return sha256(file)


def video(file, row, clips, cams):
    blind = row["tag"] == "blind"
    labels = ["A", "B"] if blind else [f"R{v}   {a}" for v in (8,9,10,11) for a in ("A","B")]
    w, h = (960, 432) if blind else (1920, 768)
    static = np.full((h,w,3), BG, np.uint8)
    static[:56] = INK
    text(static, ("BLIND " if blind else "REVIEW ")+row["key"]+"    /    30 FPS", 16, 20, .48, WHITE, 1)
    text(static, row["line"][:int(w/9.4)], 16, 43, .45, WHITE)
    views = []
    for i,label in enumerate(labels):
        x, y = (480*i,60) if blind else (480*(i//2),60+336*(i%2))
        views.append((x,y))
        static[y:y+330, x+4:x+476] = WHITE
        text(static, label, x+18,y+23,.59,INK,2)
        for side,cam in enumerate(cams):
            xp = x+5+236*side
            text(static, ("FRONT","SIDE")[side], xp+142, y+22,.44,FAINT)
            for z in (0.,.5,1.,1.5):
                v = y+287-round(z*cam[-1])
                line(static,(xp,v),(xp+233,v),LIGHT,1 if z else 2)
    n = row["frames"]
    tmp = file.with_suffix(".work.mp4")
    cmd = ["ffmpeg","-nostdin","-v","error","-threads","1","-filter_threads","1","-f","rawvideo",
           "-pixel_format","bgr24","-video_size",f"{w}x{h}","-framerate","30","-i","pipe:0",
           "-an","-map_metadata","-1","-c:v","libx264","-threads","2","-preset","veryfast","-crf","18",
           "-pix_fmt","yuv420p","-movflags","+faststart","-y",str(tmp)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for t in range(n):
            img = static.copy()
            for i,(x,y) in enumerate(views):
                for s,cam in enumerate(cams):
                    xp = x+5+236*s
                    draw(img[y+30:y+326,xp:xp+235], clips[i], t, cam)
            text(img, ("HISTORY" if t<20 else "MOTION")+f"    {(t-20)/30:+.2f} s",16,h-13,.49,INK,1)
            text(img,f"{t+1} / {n}",w-112,h-13,.45,FAINT)
            end = w-135
            line(img,(214,h-18),(end,h-18),LIGHT,5)
            line(img,(214,h-18),(214+round((end-214)*t/(n-1)),h-18),AQUA,5)
            for v in row["joins"]:
                px = 214+round((end-214)*v/(n-1))
                line(img,(px,h-28),(px,h-8),C[2],2)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        check(proc.wait() == 0, "encoding failed")
    sha = verify_video(tmp, n, w, h)
    tmp.replace(file)
    return dict(width=w, height=h, video=sha)


def render(args):
    dest, row = args
    cv2.setNumThreads(1)
    key = row["key"]
    clips = load(row)
    cams = camera(clips)
    f = dest/"videos"/(key+".mp4")
    result = video(f, row, clips, cams)
    projection = np.stack([frame(c, cams) for c in clips])
    check(projection.shape == (len(clips), row["frames"], STRIDE), "projection dimensions")
    path = dest/"frames"/(key+".bin")
    path.write_bytes(projection.tobytes())
    public = {k: row[k] for k in ("key","frames","line","title","hint","joins")}
    if row["tag"] != "blind":
        markers, curves = [], []
        for role in row["roles"]:
            group = stats_for(role)[row["tag"]]["all_items"]
            base, _ = manifest(role, row["tag"])
            events, speeds = [], []
            for step, case_id in enumerate(row["ids"]):
                z = read_npz(base/(case_id+".npz"))
                q = decode201(z["native"], z["rest"])["pose_mats"][:24,16:18].astype(float)
                speed = geodesic(q[1:], q[:-1])*30.
                a, b = np.unravel_index(np.argmax(speed), speed.shape)
                check(speed.shape == (23,2) and abs(float(speed[a,b])-group[case_id]["release"]) < .01,
                      "marker drift")
                events.append([int(row["joins"][step]+a+1), round(float(speed[a,b]),1), int(b)])
                speeds.append(np.round(speed.max(axis=1), 1).tolist())
            markers.append(max(events, key=lambda x: x[1]))
            curves.append(speeds)
        public.update(markers=markers, curves=curves)
    print("VIDEO", dest.name, key, row["frames"], flush=True)
    return dict(public, scale=[float(c[-1]) for c in cams], track=sha256(path), **result)


@lru_cache(None)
def stats_for(role):
    return load_json(root()/"measures"/(role+".json"))["motion"]


def produce(blind, jobs):
    check(1 <= jobs <= 4, "unexpected renderer concurrency")
    rows, parent = plan(blind)
    dest = root()/("blind" if blind else "review")
    for d in ("videos","frames"):
        (dest/d).mkdir(exist_ok=True, parents=True)
    check(not (dest/"manifest.json").exists(), "existing package")
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(render, ((dest,r) for r in rows.values())))
    check(len(results) == len(rows) and len(rows) in ((192,) if blind else (31,32)), "unexpected number of films")
    write(dest/"manifest.json", dict(parent=parent, clips=results, source=digest(results), code=code("films")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--blind", action="store_true")
    p.add_argument("--jobs", type=int, default=2)
    args = p.parse_args()
    produce(args.blind, args.jobs)
