"""LBS surface evidence, synchronized by frame across R6/R8/R9/R10 and by training seed."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from round1.codec import check,decode201,PARENTS,forward_kinematics,read_npz,sha256
from round3.protocol import load_json,write
from round8.handview import render,witnesses,WIDTH,HEIGHT
from round9.witness import template
from .measures import ROLES,source
from .surface import folder
from .data import root


@lru_cache(None)
def records(role,action,tag):
    doc=load_json(root()/"contact"/(role+".json"))["results"][action]
    check(doc["source"]==sha256(source(role,tag)),"wrong surface archive")
    return doc["cases"]


def points(z):
    (rest,head,left,right),_=template()
    c=decode201(z["native"],rest)
    return forward_kinematics(c["pose_mats"].astype(float),rest,PARENTS,c["transl"])


def part(t,j,q,hand):
    (_,head,left,right),_=template()
    palm=right.data@q[t,21].T+j[t,21]
    other=left@q[t,20].T+j[t,20] if hand else sum(
        p@q[t,k].T+w*j[t,k] for k,w,p in head)
    return palm,other


def close(row,seed):
    act=row["actions"][0]
    tag=row["tag"]
    code=row["ids"][0]
    hand=act in ("clap","palms")
    name="swap_clap" if tag=="swap" else act
    other=int(hand)
    topo=template()[1]
    docs={}
    loaded=[]
    for role in ROLES[seed::2]:
        docs[role]=records(role,name,tag)[code]
        f=folder(role,tag)/"motions"/(code+".npz")
        report=row["reports"][ROLES.index(role)]
        check(report["role"]==role and report["hashes"]==[sha256(f)],"unpaired movie")
        z=read_npz(f)
        loaded.append((role,*points(z)))
    # Include an old intersection, a current event and the greatest
    # remaining risk; never silently replace a missed contact.
    def moment(data):
        for key in ("cross","frames","hit"):
            if data[key]:
                return data[key][len(data[key])//2]
        return (row["frames"]-20)//2
    older=docs[ROLES[2+seed]]
    middle=docs[ROLES[4+seed]]
    newer=docs[ROLES[6+seed]]
    indices={moment(older),moment(middle),moment(newer)}
    if newer["hit"]:
        indices.add(newer["hit"][0])
    if hand and newer["frames"]:
        indices.add(newer["frames"][0])
    if not older["frames"] and older["hit"]:
        indices.add(older["hit"][0])
    if len(indices)<2:
        t=next(iter(indices))
        indices.add(t+5 if t+5<row["frames"]-20 else t-5)
    items=[]
    for t in sorted(indices):
        vec=loaded[1][1][t,16]-loaded[1][1][t,17]
        yaw=np.arctan2(vec[2],vec[0])
        parts=[]
        markers=[]
        details=[]
        for role,j,q in loaded:
            x,y=part(t,j,q,hand)
            hits=witnesses(x[topo[2]],y[topo[other]])
            check(bool(len(hits))==(t in docs[role]["hit"]),"witness mismatch")
            gap=float(cKDTree(x).query(y)[0].min())
            parts.append([(2,x),(other,y)])
            markers.append(hits)
            details.append(dict(role=role,gap=round(1000*gap,2),cross=bool(len(hits))))
        ys=np.concatenate([p[:,1] for piece in parts for _,p in piece])
        lo,hi=ys.min(),ys.max()
        width=max(np.linalg.norm(np.ptp(np.concatenate([v for _,v in piece])[:,[0,2]],axis=0))
                  for piece in parts)
        scale=min((HEIGHT-72)/max(hi-lo,.05),(WIDTH-72)/max(width,.08))
        for s,p,v in zip(details,parts,markers):
            s["images"]=[render(p,a,(lo+hi)*.5,v,False,scale,topo) for a in (yaw,yaw+np.pi/2)]
        items.append(dict(frame=int(t)+20,views=details))
    return items


def make(row):
    d=root()/"review/closeups"
    z=dict(key=row["key"],events=[close(row,i) for i in range(2)],
           input=sha256(root()/"review/manifest.json"),source=sha256(Path(__file__)))
    f=d/(row["key"]+".json")
    write(f,z)
    print("ZOOM",row["key"],[len(q) for q in z["events"]],flush=True)
    return dict(key=row["key"],file=f.name,sha256=sha256(f))


def targets():
    return [r for r in load_json(root()/"review/manifest.json")["clips"]
            if len(r["actions"])==1 and r["actions"][0] in ("salute","wipe","drink","clap","palms")]


def main(jobs):
    path=root()/"review/closeups"
    path.mkdir(exist_ok=True)
    lst=targets()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        out=list(pool.map(make,lst))
    write(path/"index.json",dict(items=out,source=sha256(Path(__file__))))
    print("DETAIL_OK",len(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--jobs",type=int,choices=(1,2,3),default=2)
    main(p.parse_args().jobs)
