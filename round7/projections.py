"""Codec-independent frame stepping. Quantize projections of delivered clips, never re-simulate."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from round1.codec import check,sha256
from round3.protocol import load_json,write
from .data import root
from .review import tracks
from .video import camera

STRIDE=340


def quant(x,t):
    out=np.rint(x).astype(t)
    check(np.max(abs(out.astype(float)-x))<=.5001,"display coordinate overflow")
    return out


def packed(clip,cams):
    pts,hands,feet,values=clip
    n=len(pts)
    cols=[pts[...,1]]
    outline=[]
    angle=np.arange(12)*np.pi/6.
    directions=np.stack((np.cos(angle),np.sin(angle))).astype("float32")
    for a,b,x,z,center,zoom in cams:
        u=(pts[...,0]-x)*a+(pts[...,2]-z)*b-center
        cols.append(u)
        for side in (0,1):
            for src,link in ((feet[:,side],7+side),(hands[side],20+side)):
                delta=src-pts[:,link:link+1]
                pos=np.stack((a*delta[...,0]+b*delta[...,2],-delta[...,1]),-1).astype("float32")
                indices=(pos @ directions).argmax(axis=1)
                poly=pos[np.arange(n)[:,None],indices]
                # Capture the exact top and bottom, even with a slanted foot.
                check(np.max(abs(poly[...,1].max(1)-pos[...,1].max(1)))<1.e-5,"missing low vertex")
                outline.append(quant(2.*zoom*poly,"i1").reshape(n,24).view("u1"))
    bones=quant(np.stack(cols,-1)*1000.,"<i2").reshape(n,-1).view("u1")
    lows=quant(values*10000.,"<i2").view("u1")
    raw=np.concatenate([bones,lows]+outline,axis=1)
    check(raw.shape==(n,STRIDE),"frame stride")
    return raw


def encode(item):
    dest,row=item
    clips=tracks(row)
    cams=camera(clips)
    raw=np.stack([packed(clip,cams) for clip in clips])
    f=dest/"frames"/(row["key"]+".bin")
    with f.open("wb") as fp:
        fp.write(raw.tobytes())
    # Quantization is used for display only. Labels and alphas use full precision.
    print("TRACK",row["key"],f.stat().st_size,flush=True)
    return dict(key=row["key"],scale=[float(v[-1]) for v in cams],
                origin=[float(v[-2]) for v in cams],sha256=sha256(f))


def run(folder,jobs):
    check(folder.isidentifier() and 1<=jobs<=4,"local output")
    dest=root()/folder
    f=dest/"manifest.json"
    data=load_json(f)
    check(data["plan"]==sha256(dest/"plan.json"),"movie lock")
    (dest/"frames").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        records=list(pool.map(encode,[(dest,r) for r in data["clips"]]))
    write(dest/"projections.json",dict(manifest=sha256(f),stride=STRIDE,items=records))
    print("TRACKS_OK",len(records))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",default="review")
    p.add_argument("--workers",type=int,default=3)
    a=p.parse_args()
    run(a.folder,a.workers)
