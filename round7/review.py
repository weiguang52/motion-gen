"""Private video manifest. Samples include prespecified slices and explicit failures."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import os

import numpy as np

from round1.codec import check, read_npz, sha256
from round3.protocol import load_json, write
from round4.baselines import datasets
from round5.clean import digest
from round5.rig import rebase
from .compare import ROLES, verify_inputs
from .data import root
from .protocol import TASKS
from .surface import groups, folder


def select(roster,evidence):
    choices = []
    def add(group,tag,mode,batch):
        choices.append((group,tag,mode,batch))
    base=roster["primary"]
    swapped={r["case_id"]:r for r in roster["swap"]}
    claps=[r for r in base if r["action"]=="clap"]
    check(len(claps)==20, "clap count")
    for i in (0,6,12,18):
        add("clap","primary","fixed",[claps[i]])
        add("clap","swap","same",[swapped[claps[i]["case_id"]]])
    for i,action in enumerate(TASKS):
        for n in (90,180):
            items=[r for r in roster["novel"] if r["action"]==action and r["future_frames"]==n]
            check(len(items)==16, "missing novel cases")
            add("novel","novel","fixed",[items[(i*2+int(n==180)*5)%16]])
    chains=defaultdict(list)
    for r in roster["turns"]:
        chains[r["chain"]].append(r)
    for i in range(3):
        items=[x for k,x in chains.items() if int(k.split("-")[1])==i]
        check(len(items)==16, "turn count")
        for idx in (0,5,10,15):
            add("turns","turns","fixed",items[idx])
    # Worst R6 surfaces and the remaining R7 failures. Selection is for inspection,
    # never used as an estimate of frequency. Statistics use the complete population.
    taken=set()
    for kind,number in (("express",3),("hold",3),("rise",4)):
        cohort=[r for r in base if r["condition"]==kind]
        for k in range(number):
            pos=0 if k==0 else 2
            def depth(r):
                return min(evidence[role,"primary"][1]["cases"][r["case_id"]]["feet_min"]
                           for role in ROLES[pos:pos+2])
            r=min((x for x in cohort if x["case_id"] not in taken),key=depth)
            add("sole","primary","before" if pos==0 else "after",[r])
            taken.add(r["case_id"])
    # Cover every other expression plus a still and an explicit rise.
    for action in ("nod","shake","wave_r","wave_l","point_r","point_l","shrug","open","arms","still","stand"):
        cohort=[r for r in base if r["action"]==action and r["case_id"] not in taken]
        def outcome(r):
            return tuple(evidence[role,"primary"][0]["scores"]["normalized"][r["case_id"]]
                         ["continuous_success"] for role in ROLES)
        failures=[x for x in cohort if not all(outcome(x)[2:])]
        add("check","primary","miss" if failures else "fixed",[(failures or cohort)[0]])
    check(len(choices)==53,"wrong review size")
    return choices


def describe(role,tag,rows,obs):
    report,mesh=obs[role,tag]
    keys=[r["case_id"] for r in rows]
    scores=[report["scores"]["normalized"][k] for k in keys]
    native=[report["scores"]["native"][k] for k in keys]
    regions=[mesh["cases"][k] for k in keys]
    return dict(role=role,passed=[int(s["continuous_success"]) for s in scores],
            display=[int(s["continuous_success"]) for s in native],joins=[int(s["seam_ok"]) for s in scores],
            speed=round(max(v["angular_peak"] for v in scores)),
            wrist=round(min(v["wrist_min_m"] for v in native)*100,2),
            hand=round(100*min(v["hands_min"] for v in regions),2),
            foot=round(100*min(v["feet_min"] for v in regions),2),
            depth=sum(v["feet5"] for v in regions),
            end=[round(100*v["xz_end_m"],2) for v in scores],
            timing=[v.get("standing_s") for v in scores],
            clap=next((v["clap"] for v in scores if "clap" in v),None),
            hashes=[report["sha256"][key] for key in keys])


def plan(trial):
    roster=groups()
    _,past=datasets()
    data={(role,tag):verify_inputs(role,tag,trial,rows,past)
          for tag,rows in roster.items() for role in ROLES}
    rows=[]
    for index,(group,tag,why,items) in enumerate(select(roster,data),1):
        actions=[r["action"] for r in items]
        line=items[0]["prompt"] if len(items)==1 else "    >    ".join(
            {"rise":"STAND UP","wave_r":"WAVE RIGHT","nod":"NOD","clap":"CLAP"}[k]+"     2.5 s" for k in actions)
        offsets=np.cumsum([20]+[r["future_frames"] for r in items]).tolist()
        rows.append(dict(key=f"{index:02}-"+items[0].get("chain",items[0]["case_id"]),
            primary=items[0]["prefix_id"],group=group,tag=tag,why=why,frames=offsets[-1],joins=offsets[:-1],
            actions=actions,prompts=[r["prompt"] for r in items],ids=[r["case_id"] for r in items],
            seeds=[r["seed"] for r in items],line=line,trial=trial,
            reports=[describe(role,tag,items,data) for role in ROLES]))
    check(len(set(r["key"] for r in rows))==len(rows),"duplicate files")
    return rows

@lru_cache(1)
def ingredients():
    from .video import limbs
    return datasets()[1],limbs()


def tracks(row):
    from .video import motion
    past,parts=ingredients()
    h=past[row["primary"]]
    tag,trial=row["tag"],row["trial"]
    clips=[]
    for variant in row["reports"]:
        role=variant["role"]
        path=folder(role,tag,trial)/"motions"
        source=root()/trial/role/"surface"/(tag+".npz")
        history=h["hy"]
        data,heights=[],[]
        with np.load(source,allow_pickle=False) as lows:
            for k,expected in zip(row["ids"],variant["hashes"]):
                f=path/(k+".npz")
                check(sha256(f)==expected,"changed render input")
                a=read_npz(f)
                rest=a["rest"]
                prefix,_=rebase(history,h["rest_joints"],rest)
                if "past" in a:
                    check(np.max(np.abs(a["past"]-prefix))<.00001, "unpaired history")
                if not data:
                    data.append(prefix)
                data.append(a["native"])
                heights.append(lows[k])
                history=rebase(a["native"][-20:],rest,h["rest_joints"])[0]
        clips.append(motion(np.concatenate(data),rest,parts,np.concatenate(heights)))
    return clips


def movie(task):
    from .video import render
    dest,row=task
    meta=render(dest,row,tracks(row))
    print("MP4",row["key"],row["frames"],flush=True)
    return dict(**row,video=meta,file="videos/"+row["key"]+".mp4")


def run(trial,name,nworkers):
    import cv2
    cv2.setNumThreads(1)
    check(name.isidentifier() and trial.isidentifier() and 1<=nworkers<=6,"folder or CPU count")
    dest=root()/name
    (dest/"videos").mkdir(parents=True,exist_ok=True)
    rows=plan(trial)
    lock=dest/"plan.json"
    obj=dict(rows=rows,digest=digest(rows),renderer=sha256(Path(__file__).with_name("video.py")),
             selector=sha256(Path(__file__)))
    if lock.exists():
        check(load_json(lock)==obj,"render plan changed")
    else:
        write(lock,obj)
    with ProcessPoolExecutor(max_workers=nworkers) as pool:
        records=list(pool.map(movie,[(dest,row) for row in rows]))
    write(dest/"manifest.json",dict(plan=sha256(lock),clips=records))
    print("FILMS",len(records),sum(r["frames"] for r in records),sha256(dest/"manifest.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trial",default="http")
    p.add_argument("--folder",default="review")
    p.add_argument("--workers",type=int,default=3)
    args=p.parse_args()
    run(args.trial,args.folder,args.workers)
