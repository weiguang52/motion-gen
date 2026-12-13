"""Create matched private videos without distributing target clips or training assets."""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from round1.codec import check, sha256, decode201, PARENTS, forward_kinematics
from round3.report import pose
from round3.protocol import load_json, write
from round4.baselines import datasets
from round5.clean import project
from round5.rig import rebase
from .checks import supplemental
from .config import output, SEEDS
from .movie import render
from .plane import geometry


# Include the previous worst hand example, a current foot failure and both sides.
CHOICES = {
    "npy": ["P01-rise-211","P02-rise-11","P12-rise-37","P32-rise-127","P21-rise-83",
            "P01-express-211","P02-express-11","P06-express-11","P16-express-37",
            "P04-express-11","P07-express-11","P08-express-11","P09-express-11",
            "P10-express-11","P01-hold-11","P12-hold-211"],
    "swap": ["P01-express-211","P02-express-11","P06-express-11","P07-express-11",
             "P08-express-37","P21-rise-83","P17-hold-83"],
    "slow": ["P02-r6slow-11","X01-r6slow-37"],
    "crossover": ["P02-r6back-11","P12-r6back-83","X01-r6back-37","X02-r6back-211",
                  "P02-r6canonical-11"],
    "extra": ["X01-no_left-11","X02-no_right-127","X01-no_rise-211","X02-no_move-37",
              "X01-wave_first-11","X02-wave_first-211","X01-rise_first-11","X02-rise_first-211",
              "X01-wide-11","X02-pitch-83"],
    "palm": ["P01-hold-11","P12-hold-211","P04-express-11","P06-express-11","P11-express-37",
             "P10-express-127"],
    "timing": ["X01-wave_first-11","X02-wave_first-211","P01-rewrite-37","P08-more-11"],
    "duration": ["P01-rise-11"],
}
LABEL = dict(wave_r="右手挥动",wave_l="左手挥动",point_l="左手指向",open="展开双臂",
             nod="点头",shake="摇头",shrug="耸肩",clap="拍手",stand="从地面起立",still="保持静止",
             no_left="挥右手，不挥左手",no_right="挥左手，不挥右手",no_rise="右手挥动，不起身",
             no_move="保持不动，不起身",wave_first="先挥右手，再站稳",rise_first="先起立，再挥右手",
             r6back="重新站起并站稳",r6canonical="从地面起立并站稳",more="先挥手，再起立",rewrite="先挥手，再起立（换词）")


def read_packs(folder, wanted, control=False):
    files = load_json(folder/("report.json" if control else "complete.json"))["files"]
    data = {}
    for name, digest in files.items():
        path = folder/name
        check(sha256(path)==digest, "invalid prediction archive")
        with np.load(path,allow_pickle=False) as f:
            ids = f["ids"].tolist()
            for i, key in enumerate(ids):
                if key in wanted:
                    check(key not in data, "duplicate clip")
                    data[key] = f["result"][i]
    check(set(data)==set(wanted),"missing clip in "+str(folder))
    return data


def raw_group(tag, rows, past, tips):
    keys = CHOICES[tag]
    table = {v["case_id"]:v for v in rows}
    sub = "crossover" if tag=="slow" else tag
    tail = [read_packs(output()/str(s)/"predictions"/sub,keys) for s in SEEDS]
    if tag == "crossover":
        pairs = {k:k.replace("-r6back-","-rise-").replace("-r6canonical-","-canonical-") for k in keys}
        ref = read_packs(project()/"cross_4k", pairs.values(), True)
        texts = load_json(project()/"cross_4k/report.json")["inputs"]
        check(all(table[k]["prompt"] == next(r["prompt"] for r in texts if r["case_id"]==v)
                  for k,v in pairs.items()), "wording mismatch")
    elif tag=="slow":
        pairs = {k:k.replace("-r6slow-","-r6canonical-") for k in keys}
        ref = read_packs(output()/str(SEEDS[0])/"predictions/crossover",pairs.values())
    else:
        pairs = {k:k for k in keys}
        folder = project()/"predictions/r5_4k/swap" if tag=="swap" else project()/"extra/r5_4k"
        ref = read_packs(folder,keys)
    for key in keys:
        row = table[key]
        h = past[row["prefix_id"]]
        clips = []
        for x in (ref[pairs[key]],tail[0][key],tail[1][key]):
            check(np.array_equal(x[:20],h["hy"]), "wrong history")
            clips.append(motion(x,h["rest_joints"],None,None))
        yield item(tag,row,clips)


def motion(x,rest,tips,lows):
    c = decode201(x,rest)
    pts = pose(c)
    cloud = None
    if tips is not None:
        j,q = forward_kinematics(c["pose_mats"],rest,PARENTS,c["transl"])
        cloud = j[:,20:22,None,:]+tips@q[:,20:22].transpose(0,1,3,2)
        check(np.max(np.abs(pts[:,:22]-j)) < .00001,"FK mismatch")
    return pts,cloud,lows


def item(tag,row,clips):
    key = row["case_id"]
    name = row.get("probe",row["action"])
    description = LABEL.get(name,LABEL[row["action"]])
    labels = ["R5   /   4k","R6 A   /   4k","R6 B   /   4k"]
    if tag=="duration":
        description = "3 秒起立，新增的逆解超时案例"
    if tag=="slow":
        labels = ["R6 A   /   canonical","R6 A   /   slowly","R6 B   /   slowly"]
        description = "慢慢起立（首列为常规起立对照）"
    if tag=="palm":
        labels = ["R5   /   4k","R6 A   /   4k","R6 A   /   palm"]
    if tag=="timing":
        labels = ["R6 A   /   normal","R6 A   /   lead","R6 B   /   lead"]
    n = row["future_frames"]
    check(all(len(x[0])==20+n for x in clips),"misaligned video")
    details = []
    for pts,_,lows in clips:
        z = pts[20:]
        v = dict(hip_end=round(float(np.median(z[-12:,0,1]))*100,1),
                 wrist=round(float(z[:,20:22,1].min())*100,1))
        if lows is not None:
            v.update(hand=int((lows[:,0]<-.05).sum()),feet=int((lows[:,1]<-.05).sum()))
        details.append(v)
    return dict(id=key,tag=tag,zh=description,prompt=row["prompt"],labels=labels,n=n,
                key=tag+"_"+key,details=details),clips


def http_group(tag, rows, past, tips):
    table = {r["case_id"]:r for r in rows}
    roles = ["r5_4k","r6_"+str(SEEDS[0]),"r6_"+str(SEEDS[1])]
    roots = [project()]+[output()/str(seed)/"http" for seed in SEEDS]
    if tag=="palm":
        roles[2] = roles[1]
        roots[2] = output()/str(SEEDS[0])/"palm"
    stored = []
    for i,(role,d) in enumerate(zip(roles,roots)):
        folder = d/"anchored"/role
        base = output()/"regions"
        if i==2 and tag=="palm":
            base = base/"palm"
        data = load_json(base/(role+".json"))
        check(sha256(base/(role+".npz")) == data["sha256"] and
              sha256(folder/"surface.json")==data["source"],"invalid regional audit")
        sums = load_json(folder/"serialized.json")["sha256"]
        with np.load(base/(role+".npz"),allow_pickle=False) as f:
            stored.append((folder,sums,{key:f[key] for key in CHOICES[tag]}))
    for key in CHOICES[tag]:
        row = table[key]
        h = past[row["prefix_id"]]
        clips = []
        for folder,sums,low in stored:
            p = folder/"motions"/(key+".npz")
            check(sha256(p)==sums[key],"wrong NPY")
            with np.load(p,allow_pickle=False) as z:
                prev,_ = rebase(h["hy"],h["rest_joints"],z["rest"])
                x = np.concatenate((prev,z["native"]))
                clips.append(motion(x,z["rest"],tips,low[key]))
        yield item(tag,row,clips)


def timed_group(past):
    folders = [output()/"phase"/(v+"_"+str(seed)) for v,seed in
               (("normal",SEEDS[0]),("quarter",SEEDS[0]),("quarter",SEEDS[1]))]
    table = {r["case_id"]:r for _,r in load_json(folders[0]/"plan.json")}
    for key in CHOICES["timing"]:
        row = table[key]
        h = past[row["prefix_id"]]
        clips = []
        for folder in folders:
            meta = load_json(folder/"result.json")["cases"][key]
            path = folder/(key+".npy")
            check(sha256(path)==meta["npy_sha256"], "wrong phase result")
            x = np.concatenate((h["hy"],np.load(path,allow_pickle=False)))
            clips.append(motion(x,h["rest_joints"],None,None))
        yield item("timing",row,clips)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group",nargs="+",choices=tuple(CHOICES),default=list(CHOICES))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    dest = output()/"review"
    (dest/"videos").mkdir(exist_ok=True,parents=True)
    sets,past = datasets()
    other,extra = supplemental()
    past.update(extra)
    tips = geometry()[-1]
    for tag in args.group:
        if tag in ("extra","crossover","swap","slow"):
            source = sets["swap"] if tag=="swap" else other["crossover" if tag=="slow" else tag]
            tasks = list(raw_group(tag,source,past,tips))
        elif tag=="timing":
            tasks = list(timed_group(past))
        else:
            tasks = list(http_group(tag,sets["primary"],past,tips))
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(render,dest,row,clips) for row,clips in tasks]
            results = [v.result() for v in jobs]
        check(len(results)==len(CHOICES[tag]),"incomplete video group")
        index = dest/(tag+".json")
        if index.exists():
            check(load_json(index)==results,"report changed")
        else:
            write(index,results)
        print("VIDEOS",tag,len(results),sum(r["n"]+20 for r in results),flush=True)


if __name__=="__main__":
    main()
