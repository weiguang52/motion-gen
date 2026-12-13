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
from round7.protocol import TASKS
from .data import parent
from .surface import groups, folder


def select(roster,evidence,trial='http'):
    choices=[]
    used=set()
    def add(group,tag,mode,batch):
        check(not any((tag,r["case_id"]) in used for r in batch),"duplicate clip")
        choices.append((group,tag,mode,batch))
        used.update((tag,r["case_id"]) for r in batch)
    def fail(tag,batch):
        return any(not evidence[role,tag][0]["scores"]["normalized"][r["case_id"]]["continuous_success"]
                   for role in ROLES[-2:] for r in batch)
    def prioritized(group,tag,series):
        missed=[batch for batch in series if fail(tag,batch)]
        add(group,tag,"miss" if missed else "fixed",(missed or series)[0])
    base=roster["primary"]
    other={r["case_id"]:r for r in roster["swap"]}
    for group,action in (("head","shake"),("clap","clap")):
        rows=[r for r in base if r["action"]==action]
        check(len(rows)==20,"core roster")
        for idx in (0,7,14):
            add(group,"primary","fixed",[rows[idx]])
            add(group,"swap","same",[other[rows[idx]["case_id"]]])
    for k in ("nod","shake"):
        prioritized("head","primary",[[r] for r in base if r["action"]==k
                                          and ("primary",r["case_id"]) not in used])
    chains=defaultdict(list)
    for r in roster["turns"]:
        chains[r["chain"]].append(r)
    for i in (1,0,2):
        items=[x for k,x in chains.items() if int(k.split("-")[1])==i]
        check(len(items)==16,"turn count")
        if trial=="centered" and i==1:
            # Same history with BOTH noises. Even-index sampling alone would
            # obscure sensitivity to the random draw on short continuations.
            for j in (0,1,12,13):
                a,b=items[j][0],items[j^1][0]
                check(a["prefix_id"]==b["prefix_id"] and a["seed"]!=b["seed"],"unpaired chain")
                add("turns","turns","noise",items[j])
            continue
        for j in ((0,7,12) if trial=="centered" else (0,6,12)):
            add("turns","turns","fixed",items[j])
        prioritized("turns","turns",[c for c in items if ("turns",c[0]["case_id"]) not in used])
    for tag in ("primary","swap"):
        subset=[r for r in roster[tag] if r["condition"]=="rise"]
        def yaw(r):
            return max(evidence[v,tag][0]["scores"]["normalized"][r["case_id"]]["yaw_max_deg"]
                       for v in ROLES[2:4])
        add("yaw",tag,"angle",[max(subset,key=yaw)])
    # R7 worst and R8 residual hands for each family. Always show a worst
    # foot case too, even if the nominal -5 cm gate has no violations.
    for limb,kind in (("hands","hold"),("hands","express"),("hands","rise"),("feet","rise")):
        for name,variants in (("before",ROLES[2:4]),("after",ROLES[-2:])):
            def depth(r):
                return min(evidence[v,"primary"][1]["cases"][r["case_id"]][limb+"_min"]
                           for v in variants)
            batch=[r for r in base if r["condition"]==kind and ("primary",r["case_id"]) not in used]
            add(limb,"primary",name,[min(batch,key=depth)])
    for key in ("wave_r","wave_l","point_r","point_l"):
        rows=[r for r in roster["swap"] if r["action"]==key and ("primary",r["case_id"]) not in used]
        prioritized("side","swap",[[r] for r in rows])
        cid=choices[-1][-1][0]["case_id"]
        add("side","primary","same",[next(r for r in base if r["case_id"]==cid)])
    for i,key in enumerate(TASKS):
        for n in (90,180):
            aligned=[r for r in roster["novel"] if r["action"]==key and r["future_frames"]==n]
            check(len(aligned)==16,"novel count")
            group="salute" if key=="salute" else "novel"
            def disagreement(row):
                k=row["case_id"]
                return sum(int(evidence[role,"novel"][0]["scores"]["normalized"][k]["continuous_success"]
                           and not evidence[role,"novel"][0]["scores"]["native"][k]["continuous_success"])
                           for role in ROLES[-2:])
            if key=="salute" and n==90 and any(map(disagreement,aligned)):
                add(group,"novel","rig",[max(aligned,key=disagreement)])
            elif n==90:
                add(group,"novel","fixed",[aligned[(2*i)%16]])
            else:
                prioritized(group,"novel",[[r] for r in aligned])
    for key in ("open","arms","shrug","still"):
        prioritized("check","primary",[[r] for r in base if r["action"]==key
                                           and ("primary",r["case_id"]) not in used])
    check(len(choices)==60,"wrong review size")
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
            deep_hand=sum(v["hands5"] for v in regions),
            yaw=[round(v["yaw_max_deg"],1) for v in scores],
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
    for index,(group,tag,why,items) in enumerate(select(roster,data,trial),1):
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
        source=(root()/trial if role.startswith("r8_") else parent()/"http")/role/"surface"/(tag+".npz")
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
