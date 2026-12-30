"""Additional unsigned hand-to-hand and hand-to-head vertex gaps, never a success gate."""
from pathlib import Path
import os

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

from round1.codec import check,decode201,forward_kinematics,read_npz,PARENTS,sha256
from round3.protocol import load_json,write
from round6.plane import SOURCE
from round7.protocol import cadence
from .data import root
from .compare import ROLES
from .surface import folder,groups
from .fingers import geometry


def assets():
    p=Path(os.environ["HYROOT"])/"scripts/gradio/static/assets/dump_wooden"
    def read(k,n,typ=np.float32):
        path=p/(k+".bin")
        check(sha256(path)==SOURCE[k],"wrong template")
        return np.fromfile(path,typ).reshape(-1,n)
    v,r=read("v_template",3),read("j_template",3)
    index=read("skinIndice",4,np.uint16)
    w=read("skinWeights",4)
    used=index[np.arange(len(index)),w.argmax(1)]==15
    v,w,index=v[used],w[used],index[used]
    check(len(v)==1825 and set(index[w>0])=={9,12,15}
          and np.abs(w.sum(1)-1.).max()<2.e-6,"head topology")
    head=[]
    for bone in (9,12,15):
        weight=(w*(index==bone)).sum(1)[:,None]
        head.append((bone,weight,(v-r[bone])*weight))
    hands=geometry()[0]
    return r[:22],head,hands[0].T,cKDTree(hands[1].T)


def distance(tree,vertices):
    # Exact discrete minimum. The first pass supplies a safe search bound.
    bound=float(tree.query(vertices[::41])[0].min())
    return min(bound,float(tree.query(vertices,distance_upper_bound=bound)[0].min()))


def best_run(gaps,n=7):
    x=np.asarray(gaps,dtype=float)
    check(x.ndim==1 and len(x)>=n>0 and np.isfinite(x).all(),"invalid gaps")
    v=np.lib.stride_tricks.sliding_window_view(x,n).max(axis=1)
    return int(v.argmin()),float(v.min())


def closing(j,q):
    # Same wrist-distance minima as the frozen proxy, now on the displayed rig.
    axes=q[:,0]@q[:,3]@q[:,6]@q[:,9]
    pos=(j-j[:,9:10])@axes
    d=gaussian_filter1d(np.linalg.norm(pos[:,20]-pos[:,21],axis=-1),.85)
    i=find_peaks(-d,prominence=.04,distance=4)[0]
    return i[(d[i]<.24)&((pos[i,20:22,1]-pos[i,16:18,1]).mean(1)>-.33)]


def measure(z,task,model):
    rest,head,left,tree=model
    check(np.array_equal(rest,z["rest"]),"wrong display rig")
    c=decode201(z["native"],rest)
    q=c["pose_mats"].astype(float)
    j,R=forward_kinematics(q,rest,PARENTS,c["transl"])
    check(np.max(np.abs(c["joints"]-j))<1.e-5,"FK mismatch")
    if task=="clap":
        idx=closing(j,q)
        check(len(idx)==cadence(j,q)["closures"],"changed cadence")
        world=left@R[idx,20].transpose(0,2,1)+j[idx,20:21]
    else:
        check(task=="salute","wrong action")
        idx=np.arange(len(j))
        # Every positive skin weight in this mask belongs to one of 3 bones.
        world=sum(pts@R[:,k].transpose(0,2,1)+w*j[:,k:k+1] for k,w,pts in head)
    local=(world-j[idx,21:22])@R[idx,21]
    gaps=[100*distance(tree,cloud) for cloud in local]
    if task=="clap":
        return dict(indices=idx.tolist(),gaps=gaps,value=sorted(gaps)[1] if len(gaps)>1 else None)
    start,value=best_run(gaps)
    return dict(start=start,gaps=gaps,value=value)


def main():
    model=assets()
    roster=groups()
    variants={}
    for trial,roles in (("centered",ROLES),("http",ROLES[-2:])):
        for role in roles:
            label=role if trial=="centered" else "initial_"+role
            variants[label]={}
            for tag,act,count in (("primary","clap",20),("novel","salute",32)):
                loc=folder(role,tag,trial)
                source=load_json(loc/"serialized.json")
                out={}
                for row in roster[tag]:
                    if row["action"]!=act:
                        continue
                    k=row["case_id"]
                    path=loc/"motions"/(k+".npz")
                    check(sha256(path)==source["sha256"][k],"wrong capture")
                    out[k]=measure(read_npz(path),act,model)
                gaps=[r["value"] for r in out.values() if r["value"] is not None]
                check(len(out)==count and len(gaps)>0,"missing cases")
                stats=dict(n=len(gaps),p_cm=np.percentile(gaps,[10,50,90]).tolist())
                variants[label][act]=dict(source=sha256(loc/"serialized.json"),values=out,stats=stats)
                print(label,act,stats,flush=True)
    write(root()/"gaps.json",dict(source=sha256(Path(__file__)),variants=variants))


def material():
    doc=load_json(root()/"gaps.json")
    check(doc["source"]==sha256(Path(__file__)),"contact geometry drift")
    for label,data in doc["variants"].items():
        first=label.startswith("initial_")
        trial="http" if first else "centered"
        for act,tag in (("clap","primary"),("salute","novel")):
            path=folder(label.removeprefix("initial_"),tag,trial)/"serialized.json"
            check(data[act]["source"]==sha256(path),"unpaired gap estimates")
    return doc["variants"]


if __name__=="__main__":
    main()
