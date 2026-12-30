"""Independent, exact triangle tests on real display vertices, with optional full sweep."""
from functools import lru_cache
import numpy as np
from round1.codec import decode201,forward_kinematics,PARENTS,check
from round8.gaps import assets,measure
from round8.crossings import topology,intersects


@lru_cache(None)
def template():
    return assets(),topology()


def check_mesh(z,action,extra=(),sweep=False):
    model,(head_f,left_f,right_f)=template()
    rig,head,left,tree=model
    gap=measure(z,action,model)
    frames=list(map(int,gap["indices"] if action=="clap" else range(gap["start"],gap["start"]+7)))
    ix=np.unique(frames+list(extra)).astype(int)
    x=z["native"]
    if sweep:
        ix=np.arange(len(x))
    check(not len(ix) or (ix.min()>=0 and ix.max()<len(x)),"invalid witness")
    hit=[]
    if len(ix):
        c=decode201(x,rig)
        j,R=forward_kinematics(c["pose_mats"][ix].astype(float),rig,PARENTS,c["transl"][ix])
        right=tree.data@R[:,21].transpose(0,2,1)+j[:,21:22]
        if action=="clap":
            other=left@R[:,20].transpose(0,2,1)+j[:,20:21]
            tri=left_f
        else:
            other=sum(pts@R[:,k].transpose(0,2,1)+w*j[:,k:k+1] for k,w,pts in head)
            tri=head_f
        possible=((right.max(1)>other.min(1))&(other.max(1)>right.min(1))).all(1)
        # Vertices in the wrist frame admit an exact separating-axis rejection.
        if possible.any():
            ids=np.flatnonzero(possible)
            a=(other[ids]-j[ids,21:22])@R[ids,21]
            possible[ids]=((tree.maxes>a.min(1))&(a.max(1)>tree.mins)).all(1)
        for k in np.flatnonzero(possible):
            if intersects(right[k,right_f],other[k,tri]):
                hit.append(int(ix[k]))
    return dict(frames=frames,cross=sorted(set(frames)&set(hit)),other=list(map(int,extra)),
                crossing_other=sorted(set(extra)&set(hit)),tested=len(ix),hit=hit,gap_cm=gap["value"])


def summary(cases):
    values=list(cases.values())
    gap=[v["gap_cm"] for v in values if v["gap_cm"] is not None]
    return dict(n=len(values),cases=sum(bool(v["cross"]) for v in values),
                frames=sum(len(v["cross"]) for v in values),total=sum(len(v["frames"]) for v in values),
                any_hit=sum(bool(v["hit"]) for v in values),hit_frames=sum(len(v["hit"]) for v in values),
                tested=sum(v["tested"] for v in values),
                paired=sum(bool(v["crossing_other"]) for v in values),
                complete=len(gap),gap_cm=float(np.median(gap)) if gap else None)
