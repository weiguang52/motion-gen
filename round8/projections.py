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

from round7.projections import packed,quant

STRIDE=342


def frame(clip,cams):
    heading=quant(clip[4]*10.,"<i2").reshape(-1,1).view("u1")
    return np.concatenate((packed(clip[:4],cams),heading),axis=1)


def encode(item):
    dest,row=item
    clips=tracks(row)
    cams=camera(clips)
    raw=np.stack([frame(clip,cams) for clip in clips])
    check(raw.shape==(6,row["frames"],STRIDE),"frame shape")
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
