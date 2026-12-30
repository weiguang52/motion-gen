"""Private, self-contained review index. All media resolve relative to the page."""
import json
from pathlib import Path

import cv2
import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json
from round4.baselines import datasets
from round4.videos import check_video
from round5.clean import project
from .config import SEEDS, output, code_id
from .review import CHOICES


def packet(seed, main, stage="http"):
    role = "r6_"+str(seed) if seed else "r5_4k"
    d = output()/str(seed)
    suffix = "palm" if stage=="palm" else ""
    base = d/stage if seed else project()
    other = d/suffix if seed else None
    label = ("A" if seed == SEEDS[0] else "B")+(" · 手掌" if suffix else "")
    raw = load_json(other/"offline.json") if seed else load_json(output()/str(SEEDS[0])/"offline.json")["base"]
    folder = base/"anchored"/role
    http = load_json(folder/"serialized.json")
    summary = load_json(folder/"summary.json")["stats"]
    mesh = load_json(folder/"surface.json")["stats"]["all"]
    hand = load_json(base/"hands.json" if seed else output()/"r5_hand.json")["stats"]
    region = load_json(output()/"regions"/suffix/(role+".json"))["stats"]
    ik = load_json(output()/"ik"/(role+".json"))["stats"] if not suffix else None
    score = http["stats"]["normalized"]
    side = sum(http["scores"]["normalized"][r["case_id"]]["continuous_success"] for r in main
               if r["condition"]=="express" and r["action"].endswith(("_r","_l")))
    primary, swap = raw["primary"],raw["swap"]
    result = dict(name=label if seed else "R5", original=primary["bitwise"],
        daily=primary["no_history"], expression=primary["express"]["passed"], side=primary["side"],
        hold=primary["hold"]["passed"], rise=primary["rise"]["passed"],
        swapped=swap["express"]["passed"], swap_side=swap["side"],
        hot=summary["0_hot"]["latency_ms"], cold=summary["0_cold"]["latency_ms"],
        npy=score["express"]["continuous_success"], npyside=side, seam=score["seam"],
        warning=sum(score[k]["warning"] for k in ("express","hold","rise")),
        wrist=hand["rise"]["wrist"], unload=hand["rise"]["contact_unload"],
        speed=primary["rise"]["over740"], armSpeed=primary["express"]["over740"],
        p95=primary["rise"]["peak_pct"][1], frames=mesh["below_frames"],
        hand_low=mesh["parts"]["hand"], deepest=mesh["min_cm"], sustained=mesh["sustained"],
        h=region["all"]["hands"], f=region["all"]["feet"], he=region["express"]["hands"],
        hh=region["hold"]["hands"],hr=region["rise"]["hands"], both=region["all"]["both"])
    if ik:
        i = ik["rise"]
        m = i["out"]
        result.update(ik_over=i["raw"]["over_740"],ik_speed=m["rate_clips"],
                ik_frames=m["rate_steps"],ik_max=m["angle_max_deg"],ik_p95=m["peak"][1],
                ik_pos=m["angle_clips"],ik_hand=i["hand_mm"][0],ik_foot=i["ankle_mm"][0],
                ik_any=ik["all"]["out"]["rate_clips"])
    if seed:
        result["passed"] = load_json(other/"decision.json")["passed"]
    return result


def semantics(seed):
    d = output()/str(seed)
    source = load_json(d/"offline.json")
    ext = source["extra"]
    data = {k:v["passed"] for k,v in source["crossover"].items()}
    data["negative"] = sum(ext[s]["passed"] for s in ("no_left","no_right","no_rise"))
    data["first"] = ext["wave_first"]["passed"]
    data["second"] = ext["rise_first"]["passed"]
    for name in ("normal","quarter"):
        info = load_json(output()/"phase"/(name+"_"+str(seed))/"result.json")
        data[name] = info["summary"]
    return data


def stills(dest,row):
    path = dest/row["file"]
    check(row["video"]==check_video(path,20+row["n"]), "changed MP4")
    stream = cv2.VideoCapture(str(path))
    n = 0
    frames = []
    # Independent 30 fps frame lookup for browsers with missing or inaccurate seeking.
    # Only one small grid is fetched on demand, never the full timeline at page load.
    row["sheets"] = []
    tile = np.empty((3*550, 4*900, 3), dtype=np.uint8)
    samples = np.linspace(19,19+row["n"],6).round().astype(int)
    try:
        while True:
            ok,img=stream.read()
            if not ok:
                break
            if n % 12 == 0:
                tile.fill(246)
            a, b = divmod(n % 12, 4)
            tile[550*a:550*(a+1),900*b:900*(b+1)] = cv2.resize(img, (900,550),
                                                                 interpolation=cv2.INTER_AREA)
            if n % 12 == 11 or n + 1 == row["n"] + 20:
                file = "videos/%s_frames%02d.jpg" % (row["key"], n//12)
                check(cv2.imwrite(str(dest/file), tile, [cv2.IMWRITE_JPEG_QUALITY,88]),"frame sheet")
                row["sheets"].append(file)
            if n in samples:
                frames.append(img)
            n+=1
    finally:
        stream.release()
    check(n==row["n"]+20 and len(frames)==6 and len(row["sheets"])==(n+11)//12, "decoder lost frames")
    cut = cv2.resize(frames[2],(1080,660),interpolation=cv2.INTER_AREA)
    thumb = cv2.resize(np.vstack([np.hstack(frames[i:i+2]) for i in (0,2,4)]),
                       (1728,1584),interpolation=cv2.INTER_AREA)
    for suffix,pic in (("poster",cut),("strip",thumb)):
        name = "videos/"+row["key"]+"_"+suffix+".jpg"
        check(cv2.imwrite(str(dest/name),pic,[cv2.IMWRITE_JPEG_QUALITY,90]),"poster write")
        row[suffix] = name
        row[suffix+"_hash"] = sha256(dest/name)


def insert_tracking(content):
    """Join the trace bounds to the original HTTP comparisons only."""
    for index, role in enumerate(["r5_4k", *["r6_"+str(s) for s in SEEDS]]):
        ik = output()/"ik"
        source = ik/(role+".json")
        expected = load_json(source)
        report = load_json(ik/(role+"_budget.json"))
        check(report["reference"]==sha256(source) and expected["variant"]==role and
              report["code"]==code_id("rate_budget","pink_audit") and
              set(report["cases"])==set(expected["cases"]) and len(report["cases"])==600 and
              not any(x["speed"] or x["outside"] for x in report["cases"].values()),"bad IK audit")
        s = report["stats"]
        content["metrics"][index].update(too_long=s["all"]["long"], express_long=s["express"]["long"],
            rise_long=s["rise"]["long"], changed=s["all"]["over5"], angle_p95=s["all"]["min_deg"][1],
            ref_hand=s["express"]["previous_hand"][0], adj_hand=s["express"]["hand"][0],
            ref_rise=s["rise"]["previous_hand"][0], adj_rise=s["rise"]["hand"][0])
        for row in content["rows"]:
            if row["tag"] not in ("npy","duration"):
                continue
            v = report["cases"][row["id"]]
            check(v["seconds"]*30==row["n"],"wrong tracking length")
            row["details"][index].update(seconds=round(v["min_time"],2),degrees=round(v["min_deg"],2))


def restore_media(dest, rows):
    """Allow rebuilding the HTML while keeping all previously verified video frames."""
    for line in (dest/"manifest.sha256").read_text().splitlines():
        digest, file = line.split(maxsplit=1)
        target = (dest/file).resolve()
        check(target.is_relative_to(dest.resolve()) and sha256(target)==digest,"review media changed")
    html = (dest/"index.html").read_text(encoding="utf-8")
    saved = json.loads(html.split("const DATA=",1)[1].split(";\nconst el=",1)[0])["rows"]
    check(len(saved)<=len(rows),"unexpected previous clips")
    for row, old in zip(rows,saved):
        check(row["key"]==old["key"] and row["video"]==old["video"] and
              row["n"]==old["n"] and len(old["sheets"])==(row["n"]+31)//12,"stale clip")
        for k in ("sheets","poster","strip","poster_hash","strip_hash"):
            row[k] = old[k]
    for row in rows[len(saved):]:
        stills(dest, row)


def build(reuse=False):
    cv2.setNumThreads(1)
    dest = output()/"review"
    rows = [x for key in CHOICES for x in load_json(dest/(key+".json"))]
    check(len(rows)==len({r["key"] for r in rows})==sum(map(len,CHOICES.values())),"missing videos")
    if reuse:
        restore_media(dest, rows)
    else:
        for row in rows:
            stills(dest,row)
    main = datasets()[0]["primary"]
    variants = [packet(k,main) for k in (0,*SEEDS)] + [packet(k,main,"palm") for k in SEEDS]
    content = dict(rows=rows,metrics=variants,semantic=[semantics(s) for s in SEEDS])
    insert_tracking(content)
    template = Path(__file__).with_name("review.html").read_text(encoding="utf-8")
    data = json.dumps(content,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    check(template.count("/*PAYLOAD*/")==1,"wrong template")
    dest_file = dest/"index.html"
    dest_file.write_text(template.replace("/*PAYLOAD*/",data), encoding="utf-8")
    files = [p for p in sorted((dest/"videos").glob("*")) if p.suffix in (".jpg",".mp4")]
    expected = [dest/f for r in rows for f in [r["file"], r["poster"], r["strip"], *r["sheets"]]]
    check(sorted(expected)==files,"missing or unexpected review assets")
    (dest/"manifest.sha256").write_text("".join(
        sha256(f)+"  "+str(f.relative_to(dest))+"\n" for f in [dest_file,*files]),encoding="utf-8")
    print("REVIEW",len(rows),sum(r["n"]+20 for r in rows),sha256(dest_file))


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--reuse-media",action="store_true")
    build(cli.parse_args().reuse_media)
