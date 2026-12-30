"""Re-score and pair every unique R13/R14/floor history. No synthesis code here."""
import csv
from collections import Counter, defaultdict
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from metrics import peaks, ROLES, compare

RUN = Path(os.environ["RUN"])
OUT = RUN / "evidence"
R2 = Path(__file__).resolve().parent.parent / "round2"
ROOTS = {k: Path(os.environ["RT6DIR" if k=="RT6" else "RTDIR"]) for k in ("C","RT","RT6")}
sys.path.insert(0, str(ROOTS["RT6"]))
import legacy as lg
import floor_core as fc
from round1.codec import decode201, sha256
from round3.metrics import geodesic
from round9.bridge import fingerprint

def load(p):
    return json.loads(p.read_text())

def prior_table(name):
    op = gzip.open if name.endswith(".gz") else open
    with op(R2 / name, "rt", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def write_table(name, rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    data = buf.getvalue().encode()
    if name.endswith(".gz"):
        data = gzip.compress(data, mtime=0)
    (OUT/name).write_bytes(data)

def check_run(root, arm):
    reg = root / "regression" / arm
    floor = root / "floor_core" / arm
    run, = [p for p in reg.glob("*/complete.json") if load(p)["kind"]=="all"]
    stamp, = floor.glob("*/complete.json")
    log = load(run)
    assert log["kind"]=="all" and log["arm"]==arm and log["launches"]==16
    assert log["startup"]==sha256(run.parent/"hello.json") and log["timing"]==sha256(run.parent/"timing.jsonl")
    assert len((run.parent/"timing.jsonl").read_text().splitlines())==192
    a,b = load(reg/"execution.json"), load(floor/"version.json")
    assert a["adapter"]==b["model"]==lg.adapter and a["arm"]==b["arm"]==arm
    assert a["protocol"]==lg.plan["sha256"]
    assert all(sha256(root/f)==v for f,v in a["code"].items())
    assert all(sha256(root/(k+".py"))==v for k,v in b["runner"].items())
    cert=load(stamp)
    assert cert["launch"]==sha256(stamp.parent/"hello.json")
    assert cert["version"]==sha256(floor/"version.json") and cert["calls"]==1416
    for path in (run, stamp):
        a=load(path.parent/"hello.json")
        assert a["profile_launches"]==16 and len(a["probes"])==7 and "4090" in a["device"]
    for folder, n in [(reg,2536),(floor,1416)]:
        assert len(list((folder/"motions").glob("*.npz")))==n
        assert len(list((folder/"motions").glob("*.json")))==n

def schedules():
    """Yield the older 600 only as part of the 2016. No double counting."""
    for i,(family,row,origin,_) in enumerate(lg.rows(),1):
        if family!="floor":
            yield family, i, row["phase"], row, origin, "regression", family+"_"+row["case_id"]
    for i,row in enumerate(fc.roster(),1):
        primary=row["group"]=="primary"
        fn="floor_"+row["item"]["case_id"] if primary else row["case_id"]
        yield "floor", i, row["group"], row, lg.origins[row["prefix"]]["hy"], (
            "regression" if primary else "floor_core"), fn

def metadata(item):
    family,i,phase,row,_,_,_=item
    action=row["item"]["action"] if family=="floor" else row["action"]
    return dict(family=family,idx=i,phase=phase,turn=row["turn"],action=action,frames=row["n"],seed=row["seed"])

def verify_source(folder, fn, arm, history, n):
    f=folder/(fn+".npz")
    rec=load(folder/(fn+".json"))
    assert rec["arm"]==arm and sha256(f)==rec["sha256"]
    assert rec["source"]==fingerprint(history) and rec["fk_mm"]<0.1
    with np.load(f,allow_pickle=False) as z:
        x=np.concatenate((z["prior"],z["motion"]))
        after=z["next_history"].copy()
    assert x.shape==(n+20,201) and after.shape==(20,201) and np.isfinite(x).all()
    assert np.max(np.abs(x[:20]-lg.rebase(history,lg.study,lg.display)[0]))<1.e-5
    assert fingerprint(after)==rec["out"]
    return x,after,rec

def score(item, rec, x):
    family,i,phase,row,_,_,_=item
    c=decode201(x,lg.display)
    j,q=c["joints"],c["pose_mats"]
    dist=np.linalg.norm(j[20]-j[19],axis=-1)
    angle=float((geodesic(q[20:23],q[19:22])*30).max())
    seam=(dist[0]<=.085 and dist.max()<=.16 and angle<=720.)
    assert bool(seam)==(not rec["seam_fail"]) and abs(angle-rec["seam_deg_s"])<0.002
    assert abs(100*dist.max()-rec["joint_cm"])<.0001 and abs(100*dist[0]-rec["root_cm"])<.0001
    speed=peaks(q[19:])
    assert abs(speed["shoulder_peak"]-rec["shoulder_deg_s"])<.002
    assert speed["shoulder_over"]==rec["shoulder_fail"]
    # Preserve the worker's full-precision verdict at a rounded -5 cm value.
    assert abs(rec["min_cm"]+5)<.0001 or rec["deep"]==int(rec["min_cm"] < -5.)
    if family=="floor":
        group={"crossed":"primary","stability":"turns"}.get(phase,phase)
        a=fc.evaluate(x,row["item"],lg.display,group)
        assert a["seam_ok"]==seam
        task=int(a["continuous_success"])
        if phase=="primary":
            assert task==rec["task"]
        structure=complete=""
    else:
        a=lg.evaluate(x,lg.display,row,detailed=False)
        assert a["seam"]==seam
        task="" if a["task"] is None else int(a["task"])
        structure=int(a["structure"])
        complete="" if a.get("complete") is None else int(a["complete"])
        assert (task,structure,complete)==(rec["task"],rec["structure"],rec["complete"])
    fields={k:rec[k] for k in ("seam_fail","joint_cm","root_cm","seam_deg_s","deep","min_cm","fk_mm")}
    return dict(task=task,structure=structure,complete=complete,**fields,**speed),j[20:]

def match_archive(ref, base, m):
    assert ref["group"]==(m["phase"] if m["family"]=="floor" else m["family"])
    assert int(ref["turn"])==m["turn"] and ref["action"]==m["action"]
    if m["family"]!="floor":
        assert ref["phase"]==m["phase"] and int(ref["frames"])==m["frames"] and int(ref["seed"])==m["seed"]
    changes={}
    for field in ("task","seam_fail","deep","structure","complete"):
        old=ref.get(field,"")
        changes["r2_"+field]=old
        changes["vs_r2_"+field]=compare(old,base[field])
    return changes

def summary(rows):
    groups=[]
    for family in ("all","standing","natural","floor"):
        for tag in ROOTS:
            subset=[r for r in rows if r["variant"]==tag and family in ("all",r["family"])]
            for phase in (["all"] if family=="all" else ["all"]+sorted({r["phase"] for r in subset})):
                a=[r for r in subset if phase in ("all",r["phase"])]
                def total(k):
                    return sum(int(t[k]) for t in a if t[k]!="")
                def valid(k):
                    return sum(t[k]!="" for t in a)
                def peak(k):
                    return max(t[k] for t in a)
                def diff(k,sign):
                    return sum(t[k]==sign for t in a)
                g=dict(family=family,phase=phase,variant=tag,n=len(a),tasks=total("task"),
                    scored=valid("task"),structure=total("structure"),checked=valid("structure"),
                    complete=total("complete"),extra=valid("complete"),gain_C=diff("vs_C",1),
                    loss_C=diff("vs_C",-1),gain_RT=diff("vs_RT",1),loss_RT=diff("vs_RT",-1),
                    lost_structure=diff("vs_RT_structure",-1),lost_complete=diff("vs_RT_complete",-1),
                    lost_old=diff("vs_r2_task",-1),changed_old_deep=sum(t["vs_r2_deep"]!=0 for t in a),
                    same_RT=total("same_RT"),max_delta_RT_mm=peak("delta_RT_mm"),
                    seam=total("seam_fail"),deep=total("deep"),added=total("added"),cleared=total("cleared"),
                    joint_cm=peak("joint_cm"),root_cm=peak("root_cm"),seam_deg_s=peak("seam_deg_s"),
                    fk_mm=peak("fk_mm"),**{k+"_over":total(k+"_over") for k in ROLES},
                    **{k+"_peak":peak(k+"_peak") for k in ROLES})
                groups.append(g)
                if phase=="all":
                    print(family,tag,len(a),"task",g["tasks"],g["scored"],"seam/deep/added/over",
                          g["seam"],g["deep"],g["added"],[g[k+"_over"] for k in ROLES],
                          "RT",g["same_RT"],g["max_delta_RT_mm"])
    return groups

def chains(rows):
    by_chain=defaultdict(list)
    for row in rows:
        if row["family"]!="floor":
            by_chain[(row["variant"],row["family"],row["chain"])].append(row)
    data=[]
    for (tag,family,index), seq in by_chain.items():
        phases=[r["phase"] for r in seq]
        if phases==["single"]:
            continue
        assert phases in (["multi"]*3,["down","seated","up"]), phases
        assert [r["turn"] for r in seq]==[1,2,3]
        task=int(all(r["task"] for r in seq)) if all(r["task"]!="" for r in seq) else ""
        data.append(dict(variant=tag,family=family,chain=index,kind=phases[0],
                         task=task,structure=int(all(r["structure"] for r in seq)),
                         seam_fail=max(r["seam_fail"] for r in seq),
                         deep=max(r["deep"] for r in seq)))
    return data

def replay():
    assert sha256(R2/"history.csv.gz")=="e3cfe069f4ba7b9010e7e070a7d8578f9a31ff8e9d10ac7baa87d51f2e12c28d"
    assert sha256(R2/"floor_core.csv.gz")=="c16c952df503f10cd8d39c0f730f1b962c571ecfe18bbd24571699c855c87f07"
    old={(r["arm"],int(r["idx"])):r for r in prior_table("history.csv.gz")}
    floors={(r["arm"],int(r["idx"])):r for r in prior_table("floor_core.csv.gz")}
    assert len(old)==10144 and len(floors)==8064
    depth={int(r["idx"]) for r in prior_table("penetration.csv") if r["arm"]=="C"}
    assert len(depth)==75
    selected=list(schedules())
    assert len(selected)==3952 and len({(x[5],x[6]) for x in selected})==3952
    for tag,base in ROOTS.items():
        check_run(base,"C" if tag=="C" else "RT")
    assert sha256(ROOTS["RT6"]/"transport.py")=="77587c022f890a3a09842f57ee8f87673dcf90be17d570a8b6842f29ebf59c42"
    assert sha256(ROOTS["RT"]/"transport.py")=="53e62450eeee3c13177c06f889263e0b210376d3445fe2600eff699ea6dbda0c"
    rows=[]
    codes={}
    before={}
    last=None
    for num,item in enumerate(selected):
        family,i,phase,row,origin,part,fn=item
        info=metadata(item)
        chain=(family,row["chain"])
        info["chain"]=codes.setdefault(chain,len(codes)+1)
        if row["turn"]!=1:
            assert last==(chain,row["turn"]-1)
        last=(chain,row["turn"])
        poses={}
        trial={}
        rec={}
        for tag,path in ROOTS.items():
            key="C" if tag=="C" else "RT"
            folder=path/part/key/"motions"
            hist=origin if row["turn"]==1 else before[tag]
            x,before[tag],record=verify_source(folder,fn,key,hist,row["n"])
            rec[tag]=record
            fields,positions=score(item,record,x)
            poses[tag]=positions
            archived=(floors if family=="floor" else old)[key,i]
            if family=="floor":
                assert int(archived["reference_deep"])==int(i in depth)
            delta=match_archive(archived,fields,info)
            trial[tag]=dict(variant=tag,**info,**fields,**delta,
                            in_reference_deep=int(family=="floor" and i in depth),
                            source_sha256=record["source"],tail_sha256=record["out"],xyz_sha256=record["motion"])
        if row["turn"]==1:
            assert len({r["source"] for r in rec.values()})==1
        for tag, result in trial.items():
            for k in ("C","RT"):
                result["vs_"+k]=compare(trial[k]["task"],result["task"])
                result["vs_"+k+"_structure"]=compare(trial[k]["structure"],result["structure"])
                result["vs_"+k+"_complete"]=compare(trial[k]["complete"],result["complete"])
                result["same_"+k]=int(rec[k]["motion"]==rec[tag]["motion"])
                result["delta_"+k+"_mm"]=round(float(1000*np.linalg.norm(poses[tag]-poses[k],axis=-1).max()),7)
            result["added"]=int(result["deep"]>result["in_reference_deep"])
            result["cleared"]=int(result["deep"]<result["in_reference_deep"])
            rows.append(result)
        if (num+1)%400==0:
            print(num+1,"paired histories rechecked",flush=True)
    task_chains=chains(rows)
    assert len(task_chains)==(128+256+8+16)*3
    write_table("histories.csv.gz",rows)
    write_table("by_group.csv",summary(rows))
    write_table("chains.csv",task_chains)
    watch=[r for r in rows if r["variant"]=="RT6" and (r["deep"] or r["added"] or r["cleared"]
           or r["over_steps"] or r["seam_fail"] or r["vs_RT"]<0 or r["vs_C"]<0)]
    if watch:
        write_table("watch.csv",[{k:v for k,v in r.items() if not k.endswith("_sha256")} for r in watch])
    print(len(rows),"trial records",len(task_chains),"chains",len(watch),"RT6 rows to inspect")

if __name__=="__main__":
    replay()
