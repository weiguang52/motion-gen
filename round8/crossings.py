"""Strict triangle crossings on the display template. Diagnostic only, no response edits."""
from pathlib import Path
import os

import numpy as np
from scipy.spatial import cKDTree
from round1.codec import check,sha256,decode201,forward_kinematics,PARENTS,read_npz
from round3.protocol import load_json,write
from . import gaps
from .data import root
from .surface import folder

FACES="777b0806d2843c797ed18644eecc11466ff822b33b02d263c22f8ad3730e9bb5"


def topology():
    d=Path(os.environ["HYROOT"])/"scripts/gradio/static/assets/dump_wooden"
    check(sha256(d/"faces.bin")==FACES,"wrong display mesh")
    f=np.fromfile(d/"faces.bin",np.uint16).reshape(-1,3)
    w=np.fromfile(d/"skinWeights.bin",np.float32).reshape(-1,4)
    joints=np.fromfile(d/"skinIndice.bin",np.uint16).reshape(-1,4)
    index=joints[np.arange(len(w)),w.argmax(1)]
    def subset(ids,expected):
        keep=np.isin(index,ids)
        # Deliberately omit transition triangles crossing anatomical labels.
        sub=f[keep[f].all(1)]
        check(len(sub)==expected,"changed face ownership")
        return (np.cumsum(keep)-1)[sub]
    return subset([15],3558),subset([20,*range(22,37)],4590),subset([21,*range(37,52)],4590)


def piercing(a,b):
    """Segment from one triangle strictly through another triangle's interior."""
    origin=b[:,0]
    e=b[:,1]-origin
    f=b[:,2]-origin
    normal=np.cross(e,f)
    rel=a-origin[:,None]
    d=(rel*normal[:,None]).sum(-1)
    # Both ends must lie on opposite sides at least 10 micrometres off the plane.
    tol=1.e-5*np.linalg.norm(normal,axis=-1)
    end=np.roll(d,-1,axis=1)
    i,k=np.where((d*end<0.)&(np.abs(d)>tol[:,None])&(np.abs(end)>tol[:,None]))
    if not len(i):
        return False
    t=(d[i,k]/(d[i,k]-end[i,k]))[:,None]
    p=(1.-t)*rel[i,k]+t*rel[i,(k+1)%3]
    n=normal[i]
    area=(n*n).sum(-1)
    x=(np.cross(p,f[i])*n).sum(-1)
    y=(np.cross(e[i],p)*n).sum(-1)
    return bool(((x>1.e-5*area)&(y>1.e-5*area)&(x+y<.99999*area)).any())


def intersects(a,b):
    # AABB clipping followed by a conservative bounding-sphere test.
    def clip(x,y):
        return x[((x.min(1)<y.max((0,1)))&(x.max(1)>y.min((0,1)))).all(1)]
    a=clip(a,b)
    if not len(a):
        return False
    b=clip(b,a)
    if not len(b):
        return False
    x,y=a.mean(1),b.mean(1)
    radius=np.linalg.norm(a-x[:,None],axis=-1).max()+np.linalg.norm(b-y[:,None],axis=-1).max()
    pairs=cKDTree(x).sparse_distance_matrix(cKDTree(y),radius+1.e-10,output_type="coo_matrix")
    l,r=a[pairs.row],b[pairs.col]
    ok=((l.max(1)>=r.min(1))&(r.max(1)>=l.min(1))).all(1)
    l,r=l[ok],r[ok]
    return piercing(l,r) or piercing(r,l)


def main():
    doc=gaps.material()
    rest,head,left,tree=gaps.assets()
    head_f,left_f,right_f=topology()
    output={}
    for label,arms in doc.items():
        role=label.removeprefix("initial_")
        trial="http" if label!=role else "centered"
        output[label]={}
        for act,tag in (("clap","primary"),("salute","novel")):
            path=folder(role,tag,trial)
            record=load_json(path/"serialized.json")
            info=arms[act]["values"]
            cases={}
            flags=[]
            for cid,item in sorted(info.items()):
                file=path/"motions"/(cid+".npz")
                check(sha256(file)==record["sha256"][cid],"wrong capture")
                z=read_npz(file)
                check(np.array_equal(z["rest"],rest),"template mismatch")
                ix=(item["indices"] if act=="clap" else list(range(item["start"],item["start"]+7)))
                values=[]
                if ix:
                    x=decode201(z["native"][ix],rest)
                    j,R=forward_kinematics(x["pose_mats"].astype(float),rest,PARENTS,x["transl"])
                    right=tree.data@R[:,21].transpose(0,2,1)+j[:,21:22]
                    if act=="clap":
                        other=left@R[:,20].transpose(0,2,1)+j[:,20:21]
                        idx=left_f
                    else:
                        other=sum(pts@R[:,k].transpose(0,2,1)+w*j[:,k:k+1] for k,w,pts in head)
                        idx=head_f
                    for a,b in zip(right,other):
                        values.append(intersects(a[right_f],b[idx]))
                cases[cid]=dict(indices=ix,cross=values)
                flags+=values
            stats=dict(clips=sum(any(r["cross"]) for r in cases.values()),
                       measured=sum(bool(r["indices"]) for r in cases.values()),
                       crossings=sum(flags),tested=len(flags))
            output[label][act]=dict(stats=stats,cases=cases)
            print(label,act,stats,flush=True)
    write(root()/"crossings.json",dict(source=sha256(Path(__file__)),faces=FACES,
        gaps=sha256(root()/"gaps.json"),variants=output))


def material():
    doc=load_json(root()/"crossings.json")
    check(doc["source"]==sha256(Path(__file__)) and doc["gaps"]==sha256(root()/"gaps.json")
          and doc["faces"]==FACES,"crossing provenance")
    return doc["variants"]


if __name__=="__main__":
    main()
