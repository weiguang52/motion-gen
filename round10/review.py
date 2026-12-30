"""Eight synchronized tracks per case. The full roster, not this selection, determines scores."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from round1.codec import check,read_npz,sha256
from round3.protocol import load_json,write
from round4.baselines import datasets
from round5.clean import digest
from round5.rig import rebase
from round7.protocol import TASKS
from .bridge import roster
from .data import root
from .measures import ROLES,archive,base
from .surface import folder


def choose(groups,docs,meshes):
    used=set()
    result=[]
    def exists(tag,items):
        return any((tag,r["case_id"]) in used for r in items)
    def add(section,tag,reason,batch):
        check(len(batch)>0 and not exists(tag,batch),"duplicate review")
        used.update((tag,r["case_id"]) for r in batch)
        result.append((section,tag,reason,batch))
    def missed(role,tag,batch,view="normalized"):
        return any(not docs[role,tag]["scores"][view][r["case_id"]]["continuous_success"] for r in batch)
    def hard(section,tag,options):
        candidates=[c for c in options if not exists(tag,c)]
        bad=[v for v in candidates if any(missed(role,tag,v) for role in ROLES[-2:])]
        add(section,tag,"miss" if bad else "fixed",(bad or candidates)[0])
    def chains(tag):
        ordered=defaultdict(list)
        for r in groups[tag]:
            ordered[r["chain"]].append(r)
        return ordered
    repeated=chains("stability")
    # Explicit comparisons across new draws of an identical history and sentence.
    for i in (0,5):
        for s in (0,3,8,15):
            add("noise","stability","noise",list(repeated.values())[16*i+s])
    # Add a difficult noise for each training seed on two existing histories.
    # This only adds review footage. Scores are computed on the full grid.
    for role in ROLES[-2:]:
        best=min(range(16),key=lambda s:sum(not missed(role,"stability",v)
                 for v in list(repeated.values())[s::16]))
        for i in (0,5):
            batch=list(repeated.values())[16*i+best]
            if not exists("stability",batch):
                add("noise","stability","stress",batch)
    hard("noise","stability",list(repeated.values()))
    improved=[v for v in repeated.values() if not exists("stability",v) and
              any(missed(role,"stability",v) for role in ROLES[2:4]) and
              not any(missed(role,"stability",v) for role in ROLES[-2:])]
    if improved:
        add("noise","stability","gain",improved[0])
    for key in ("wave_r","wave_l","point_r","point_l"):
        for t in (90,180):
            subset=[[r] for r in groups["crossed"] if r["action"]==key and r["future_frames"]==t]
            hard("words","crossed",subset)
        hard("side","swap",[[r] for r in groups["swap"] if r["action"]==key])
        match=result[-1][3][0]["case_id"]
        add("side","primary","same",[next(r for r in groups["primary"] if r["case_id"]==match)])
    for key in ("clap","shake","nod"):
        section="clap" if key=="clap" else "head"
        subset=[r for r in groups["primary"] if r["action"]==key]
        for index in (0,7,14):
            item=subset[index]
            add(section,"primary","fixed",[item])
            add(section,"swap","same",[next(r for r in groups["swap"] if r["case_id"]==item["case_id"])])
        hard(section,"primary",[[r] for r in subset])
    for key in TASKS:
        for t in (90,180):
            items=[r for r in groups["novel"] if r["action"]==key and r["future_frames"]==t]
            if key=="salute":
                add("face","novel","fixed",[items[1]])
                unresolved=[r for r in items if not exists("novel",[r]) and any(
                    missed(role,"novel",[r],"native") for role in ROLES[-2:])]
                if unresolved:
                    add("face","novel","display",[unresolved[0]])
            elif t==90:
                add("face" if key in ("drink","wipe") else "novel","novel","fixed",[items[3]])
            else:
                hard("face" if key in ("drink","wipe") else "novel","novel",[[r] for r in items])
    turns=chains("turns")
    for typ in (0,1,2):
        items=[b for k,b in turns.items() if int(k.split("-")[1])==typ]
        for i in (0,1,12):
            add("chain","turns","noise" if i<2 else "fixed",items[i])
        hard("chain","turns",items)
    for limb,kind in (("hands","hold"),("hands","express"),("hands","rise"),("feet","rise")):
        for reason,versions in (("before",ROLES[2:4]),("after",ROLES[-2:])):
            items=[r for r in groups["primary"] if r["condition"]==kind and not exists("primary",[r])]
            def depth(r):
                return min(meshes[v,"primary"]["cases"][r["case_id"]][limb+"_min"] for v in versions)
            add("floor","primary",reason,[min(items,key=depth)])
    for key in ("open","arms","shrug","still"):
        hard("basic","primary",[[r] for r in groups["primary"] if r["action"]==key])
    # Make any unresolved intersections and the widest missed clap visible.
    for role in ROLES[-2:]:
        contact=load_json(root()/"contact"/(role+".json"))["results"]
        for act in ("clap","swap_clap","salute","wipe","drink","palms"):
            tag="primary" if act=="clap" else "swap" if act=="swap_clap" else "novel"
            options=contact[act]["cases"]
            candidates=[(len(r["hit"]),k) for k,r in options.items() if r["hit"]]
            reason="cross"
            if not candidates and act=="clap":
                reason="gap"
                candidates=[(r["gap_cm"],k) for k,r in options.items() if r["gap_cm"] is not None]
            if candidates:
                code=max(candidates)[1]
                item=next(v for v in groups[tag] if v["case_id"]==code)
                if not exists(tag,[item]):
                    add("clap" if tag!="novel" else "face",tag,reason,[item])
    # Display examples of the actual new question, including misses and
    # changes in both directions. Never replace the complete comparison.
    observed = {v: load_json(root()/"observed"/(v+".json"))["items"] for v in ROLES[4:]}
    def items(tag, r):
        return [observed[v][tag]["cases"][r["case_id"]] for v in ROLES[4:]]
    for side in ("r","l"):
        for act, section, field in (("point_", "proof", "single"), ("wave_", "arc", "full")):
            for length in (90,180):
                pool=[r for r in groups["crossed"] if r["action"]==act+side and r["future_frames"]==length]
                for positive in (True,False):
                    options=[]
                    for r in pool:
                        if exists("crossed",[r]):
                            continue
                        x=items("crossed",r)
                        old=sum(int(v[field]) for v in x[:2])
                        new=sum(int(v[field]) for v in x[2:])
                        back=sum(int(v.get("repeated",False)) for v in x[2:])
                        rank=(new,new-old) if positive else (back,-new,old-new)
                        options.append((rank,r))
                    if not options:
                        continue
                    _,r=max(options,key=lambda z:z[0])
                    x=items("crossed",r)[2:]
                    why="strong" if all(v[field] for v in x) else (
                         "again" if any(v.get("repeated") for v in x) else "fragile")
                    add(section,"crossed",why,[r])
    for batch in list(repeated.values()):
        if batch[0]["seed"]==125041 and not exists("stability",batch):
            add("noise","stability","stress",batch)
            break
    for batch in turns.values():
        if not exists("turns",batch) and any(missed(v,"turns",batch,view)
                for v in ROLES[-2:] for view in ("native","normalized")):
            add("chain","turns","sequence",batch)
    check(81<=len(result)<=157,"incomplete review")
    return result


def describe(role,tag,items,docs,meshes):
    doc=docs[role,tag]
    keys=[r["case_id"] for r in items]
    study=[doc["scores"]["normalized"][k] for k in keys]
    display=[doc["scores"]["native"][k] for k in keys]
    surface=meshes.get((role,tag))
    regions=[surface["cases"][k] for k in keys] if surface else []
    return dict(role=role,passed=[int(s["continuous_success"]) for s in study],
                display=[int(s["continuous_success"]) for s in display],
                joins=[int(s["seam_ok"]) for s in study],
                speed=round(max(v["angular_peak"] for v in study)),
                yaw=round(max(v["yaw_max_deg"] for v in study),1),
                hand=round(100.*min(v["hands_min"] for v in regions),2) if regions else None,
                foot=round(100.*min(v["feet_min"] for v in regions),2) if regions else None,
                hashes=[doc["sha256"][k] for k in keys])


def plan():
    docs={}
    meshes={}
    groups=roster()
    for role in ROLES:
        for tag in groups:
            docs[role,tag]=archive(role,tag)
            f=base(role)/"surface"/(tag+".json")
            if f.exists():meshes[role,tag]=load_json(f)
    out=[]
    for i,(section,tag,why,items) in enumerate(choose(groups,docs,meshes),1):
        offsets=np.cumsum([20]+[r["future_frames"] for r in items]).tolist()
        actions=[r["action"] for r in items]
        subtitle=items[0]["prompt"] if len(items)==1 else "   >   ".join(k.upper() for k in actions)
        check(all(v["prefix_id"]==items[0]["prefix_id"] for v in items),"base mismatch")
        out.append(dict(key=f"{i:02}_{section}",group=section,tag=tag,why=why,
             primary=items[0]["prefix_id"],line=subtitle,frames=offsets[-1],joins=offsets[:-1],
             ids=[v["case_id"] for v in items],prompts=[v["prompt"] for v in items],
             trace_turn=next((i for i,act in enumerate(actions) if act.startswith(("wave_","point_")) or act=="diagonal"),None),
             actions=actions,seeds=[v["seed"] for v in items],
             reports=[describe(role,tag,items,docs,meshes) for role in ROLES]))
    return out


@lru_cache(1)
def ingredients():
    from .video import limbs
    return datasets()[1],limbs()


def wrist(z, action):
    from round8.quality import kinematics
    from .metrics import measure
    x=z["native"][:,75:135]
    _,p=kinematics(x,np.ones(10),z["rest"])
    side=int(action.endswith("_r"))
    arm=p[:,8+side]-p[:,4+side]
    arm[:,0]*=1-2*side
    if action=="diagonal":
        from .direction import angle_evidence
        from round3.metrics import smooth
        info=angle_evidence(smooth(arm))
    else:
        info=measure(x,z["rest"],action)
    # Store the raw FK trace, not a fitted curve. Quantize for HTML only.
    return dict(mm=np.rint(1000*arm).astype(int).tolist(),
                info=info)


def tracks(row):
    from .video import motion
    past,parts=ingredients()
    h=past[row["primary"]]
    tag=row["tag"]
    clips=[]
    traces=[]
    for v in row["reports"]:
        role=v["role"]
        path=folder(role,tag)/"motions"
        history=h["hy"]
        data=[]
        heights=base(role)/"surface"/(tag+".npz")
        # Older supplemental captures store the motion without LBS curves.
        # Their hand/foot extents are computed directly from the same mesh.
        lows=None
        if heights.exists():
            with np.load(heights,allow_pickle=False) as a:
                lows=np.concatenate([a[k] for k in row["ids"]])
        else:
            check(tag in ("stability","crossed") and not role.startswith(("r9_","r10_")),"missing height audit")
        for turn,(k,expected) in enumerate(zip(row["ids"],v["hashes"],strict=True)):
            f=path/(k+".npz")
            check(sha256(f)==expected,"changed motion")
            z=read_npz(f)
            if turn==row["trace_turn"]:
                traces.append(wrist(z,row["actions"][turn]))
            rest=z["rest"]
            prefix=rebase(history,h["rest_joints"],rest)[0]
            if "past" in z:
                check(np.max(np.abs(z["past"]-prefix))<.00001,"unpaired history")
            if not data:data.append(prefix)
            data.append(z["native"])
            history=rebase(z["native"][-20:],rest,h["rest_joints"])[0]
        clips.append(motion(np.concatenate(data),rest,parts,lows))
    return clips,traces


def movie(item):
    from .video import render,camera
    from round8.projections import frame,STRIDE
    dest,row=item
    clips,traces=tracks(row)
    meta=render(dest,row,clips)
    cams=camera(clips)
    raw=np.stack([frame(clip,cams) for clip in clips])
    check(raw.shape==(8,row["frames"],STRIDE),"frame dimensions")
    f=dest/"frames"/(row["key"]+".bin")
    f.write_bytes(raw.tobytes())
    projection=dict(scale=[float(v[-1]) for v in cams],origin=[float(v[-2]) for v in cams],sha256=sha256(f))
    print("MP4",row["key"],row["frames"],flush=True)
    return dict(**row,video=meta,traces=traces,projection=projection,file="videos/"+row["key"]+".mp4")


def render_all(jobs):
    import cv2
    cv2.setNumThreads(1)
    dest=root()/"review"
    for f in ("frames","videos"):
        (dest/f).mkdir(parents=True,exist_ok=True)
    rows=plan()
    path=dest/"plan.json"
    lock=dict(rows=rows,digest=digest(rows),code=sha256(Path(__file__)),
              render=sha256(Path(__file__).with_name("video.py")))
    if path.exists():
        check(load_json(path)==lock,"different render plan")
    else:
        write(path,lock)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        films=list(pool.map(movie,[(dest,r) for r in rows]))
    write(dest/"manifest.json",dict(plan=sha256(path),clips=films))
    print("MOVIES_OK",len(films),sum(r["frames"] for r in films),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,choices=(1,2,3,4),default=2)
    render_all(p.parse_args().jobs)
