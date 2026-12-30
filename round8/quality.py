"""Use measured train-only examples as positives. No action detector or evaluation rows."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from round1.codec import check,sha256,read_npz,rot6d_to_matrix,PARENTS
from round3.protocol import PACK,write,load_json
from round5.clean import digest
from .data import root,records,TEACHER,SOURCE

# All axes, joints and endpoints are in the torso frame. Preserve direction
# across bones rather than pooled motion energy, which loses the rotation axis.
def kinematics(x,mask,rest):
    n=len(x)
    q=np.broadcast_to(np.eye(3),(n,22,3,3)).copy()
    active=np.where(np.asarray(mask)>0)[0]
    check(len(active)>0 and n>=10,"missing observation")
    q[:,active+12]=rot6d_to_matrix(x.reshape(n,10,6)[:,active])
    p=np.zeros((n,22,3))
    for j in range(12,22):
        parent=PARENTS[j]
        p[:,j]=p[:,parent]+q[:,parent]@(rest[j]-rest[parent])
        q[:,j]=q[:,parent]@q[:,j]
    return q[:,12:],p[:,12:]


def unit(x):
    a=np.asarray(x).ravel()
    return a/max(float(np.linalg.norm(a)),1.e-7)


def descriptor(x,mask,rest):
    q,p=kinematics(x,mask,rest)
    # Suppress wrapping near pi in static features, use relative rotations for changes.
    m=mask[:,None]
    a=gaussian_filter1d(q,1.15,axis=0)
    pos=gaussian_filter1d(p,1.15,axis=0)
    pose=(q.mean(0)-np.eye(3))*m[:,:,None]
    blocks=[.62*unit(pose), .55*unit(pos.mean(0)*m)]
    scales=[]
    for lag in (4,15):
        norm=max(min(len(x)//3,lag),1)
        d=Rotation.from_matrix((q[norm:]@q[:-norm].transpose(0,1,3,2)).reshape(-1,3,3))
        delta=gaussian_filter1d(d.as_rotvec().reshape(-1,10,3),1.,axis=0)*m
        # Per-axis RMS, signed orientation covariance and spatial spread.
        cv=np.einsum("tji,tjk->jik",delta,delta)/len(delta)
        extent=np.sqrt(np.maximum(np.diagonal(cv,axis1=-2,axis2=-1),0))
        speed=np.sqrt(np.square((pos[norm:]-pos[:-norm])*m).mean(0))
        blocks.extend([.62*unit(extent),.61*unit(cv),.42*unit(speed)])
        scales.append(np.linalg.norm(extent))
    blocks.extend([.85*unit(np.std(pos,0)*m),.42*unit(np.std(a,0)*m[:,:,None]),
                   .43*np.log1p(np.array(scales)*6.)])
    # Use within-sample return statistics without prescribing a period.
    dpos=np.diff(a,axis=0).reshape(len(x)-1,-1)
    persistence=[]
    for lag in (3,6,10,16,24):
        lag=min(lag,len(dpos)-2)
        persistence.append(unit(dpos[:-lag])@unit(dpos[lag:]))
    blocks.append(.29*np.asarray(persistence))
    feature=np.concatenate(blocks)
    check(np.isfinite(feature).all(),"invalid descriptor")
    return feature


def travel_signature(x,mask,rest):
    q,p=kinematics(x,mask,rest)
    # Compare each active endpoint in the common anatomical frame. Include
    # a local forward marker so axial motion of a terminal joint is visible.
    ids=(3,8,9)
    end=p[:,ids]
    tips=end+q[:,ids][...,2]*.15
    sm=gaussian_filter1d(np.concatenate([end,tips],1),1.5,axis=0)
    reach=np.ptp(sm,axis=0)
    back=(np.abs(np.diff(sm,axis=0)).sum(0)-reach).clip(0.)/(len(x)/90.)
    return np.stack((reach,back)).reshape(-1)


def reliability(quality,ref,proposals):
    # Reduce trust when the teacher lacks an excursion common to real
    # observations. No real clip is rejected, retimed, or favoured by size.
    low=np.percentile(ref,35,axis=0)
    scale=np.maximum(np.percentile(ref,75,axis=0)-np.percentile(ref,25,axis=0),.65*low)
    lack=np.maximum(low-proposals,0)/(scale+.018)
    gap=np.sqrt((np.sort(lack,axis=1)[:,-4:]**2).mean(1))
    return quality*np.exp(-2.8*gap**2),gap


def neighbours(matrix):
    # Mean of the closest small neighbourhood. A singleton duplicate cannot dominate.
    n=min(4,matrix.shape[1])
    return np.partition(matrix,n-1,axis=1)[:,:n].mean(1)


def agreement(real,teacher,other=None):
    check(len(real)>4 and len(teacher)>0,"insufficient reference")
    d=cdist(real,real)
    np.fill_diagonal(d,np.inf)
    peer=neighbours(d)
    eps=max(1.e-4,np.quantile(peer,.8))
    same=neighbours(cdist(teacher,real))
    # Probability decreases smoothly beyond the leave-one-out neighbourhood.
    z=4.*(1.16-same/eps)
    evidence=np.zeros_like(z)
    if other is not None and len(other)>0:
        rival=neighbours(cdist(teacher,other))
        evidence=(rival-same)/eps
        z+=4.*np.minimum(evidence+.08,0.)
    return 1./(1.+np.exp(-np.clip(z,-16,16))),same/eps,evidence


def references(rows):
    # Each unpaired replay prompt has its own source in the training pack.
    # Compare only observed channels. Read no base height or feet as targets.
    refs=defaultdict(list)
    for _,x,m,t,f,k in rows:
        if f=="real" and k is None:
            refs[t[0]].append((x,m))
    for r in load_json(PACK/"round3.json")["records"]:
        if r["pool"]!="gesture_replay":
            continue
        f=PACK/"features"/(r["id"]+".npz")
        check(r["split"]=="train" and sha256(f)==r["sha256"],"bad replay provenance")
        refs[r["text"]].append((read_npz(f)["hy"][:,75:135],np.ones(10,dtype=np.float32)))
    return refs


def compute(rows,rest):
    out={}; cl=defaultdict(list)
    for i,r in enumerate(rows):
        if r[5] is not None and r[4] in ("real","paired"):
            cl[r[4],r[5]].append(i)
    keys={k for f,k in cl if f=="real"}
    feat={i:descriptor(rows[i][1],rows[i][2],rest) for ix in cl.values() for i in ix}
    radius=[]
    for label in sorted(keys):
        real=cl["real",label]
        m=rows[real[0]][2]
        check(all(np.array_equal(rows[j][2],m) for j in real+cl["paired",label]),"support changed")
        pos=np.stack([feat[i] for i in real])
        negative=[feat[j] for k in sorted(keys-{label}) for j in cl["real",k]
                  if np.array_equal(m,rows[j][2])]
        radius.extend(cdist(pos,pos)[np.triu_indices(len(pos),1)])
        paired=cl["paired",label]
        if not paired:
            continue
        expected={s for j in real for s in rows[j][3]}
        check(all(rows[i][3][0] in expected for i in paired),"unmatched paired text")
        w,d,z=agreement(pos,np.stack([feat[i] for i in paired]),negative)
        def travel(group):
            return np.stack([travel_signature(rows[i][1],m,rest) for i in group])
        trust,gap=reliability(w,travel(real),travel(paired))
        for i,a,b,c,e,g in zip(paired,trust,d,z,w,gap):
            out[rows[i][0]]=dict(quality=float(a),positive_distance=float(b),peer=float(e),deficit=float(g),
                    contrast=float(c),references=len(real),family="paired",label=label)
    refs=references(rows)
    scale=max(.001,float(np.quantile(radius,.60)))
    for sid,x,mask,phrases,origin,label in rows:
        if origin!="diverse":
            continue
        targets=refs[phrases[0]]
        check(bool(targets),"open prompt without a reference")
        d=min(np.linalg.norm(descriptor(x,m,rest)-descriptor(v,m,rest)) for v,m in targets)/scale
        out[sid]=dict(quality=float(1./(1.+np.exp(np.clip(4.*(d-1.),-16,16)))),
                      positive_distance=float(d),references=len(targets),family="diverse")
    check(len(out)==len([r for r in rows if r[4]!="real"]),"teacher coverage")
    return out


def recipe():
    return {n:sha256(Path(__file__).with_name(n+".py")) for n in ("quality","data")}


def load():
    p=root()/"agreement.json"
    obj=load_json(p)
    check(obj["source"]==recipe() and obj["digest"]==digest(obj["rows"])
        and obj["teacher"]==TEACHER and obj["parent"]==SOURCE and
        obj["delta"]==sha256(root()/"delta/manifest.json"),"stale calibration")
    return obj["rows"]


if __name__=="__main__":
    rows=records()[0]
    rest=np.load(PACK/"rest.npy",allow_pickle=False)
    result=compute(rows,rest)
    group=defaultdict(list)
    for r in result.values():
        group[r.get("label","open_replay")].append(r["quality"])
    for k,v in group.items():
        print(k,len(v),np.round(np.percentile(v,[10,50,90]),3),round(np.mean(v),3))
    write(root()/"agreement.json",dict(source=recipe(),teacher=TEACHER,parent=SOURCE,
          delta=sha256(root()/"delta/manifest.json"),rows=result,digest=digest(result)))
    print("SCORES_OK",len(load()))
