"""Measure cross-process drift on the exact saved R8 HTTP requests, including self-fed chains."""
import argparse
from pathlib import Path
import os
import sys

import numpy as np

from round1.codec import check, decode201, read_npz, sha256
from round3.protocol import load_json, write
from round5.clean import digest
from round5.loopback import BASE, benchmark, cases, verify_archive
from .compare import ROLES, locked_output
from .crossed import sources
from .data import root
from .loopback import replay
from .surface import groups


def collect(role, dry):
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="1","private GPU only")
    source=Path(os.environ["ORIG"])/"code"
    verify_archive(source)
    sys.path.insert(0,str(source))
    from serve.generate_server import GenerateRequest
    import serve.hymotion_backend
    entry,identity,fused=sources("centered",role)
    _,orig=locked_output(role,"centered")
    rows,past=cases()
    check(fused and orig["plan"]==digest(rows) and rows==load_json(identity.parent/"plan.json"),
          "different service plan")
    print("RESTART",BASE,role,orig["plan"],flush=True)
    if dry:
        return
    out=root()/"restart"/role
    out.mkdir(parents=True,exist_ok=False)
    write(out/"identity.json",load_json(identity))
    os.environ["R8_FUSE"]="1"
    scratch=root()/"tmp"/"restart"
    scratch.mkdir(exist_ok=True)
    logs=benchmark(role,out,rows,past,source,True,entry=entry,scratch=scratch,replay=replay)
    check(len(logs)==160 and load_json(out/"startup.json")["profile_launches"]==16,"graph replay")
    write(out/"run.json",stamp(out,identity,entry,rows))


def stamp(out,identity,entry,rows):
    return dict(model=sha256(identity),plan=digest(rows),entry=sha256(entry),base=BASE,
                startup=sha256(out/"startup.json"),timing=sha256(out/"timing.jsonl"),
                code=sha256(Path(__file__)),evidence={k:sha256(out/k/"serialized.json") for k in groups()})


def differences(role,tag,rows):
    base=root()/"centered"/role/tag
    again=root()/"restart"/role/tag
    a,b=(load_json(p/"serialized.json") for p in (base,again))
    check(digest(rows)==a["eval_set"]==b["eval_set"] and a["variant"]==b["variant"]==role,
          "different replays")
    flags=("action_ok","still","transfer","side_ok","stand","seam_ok","success","continuous_success")
    changed={rig:{name:[] for name in flags} for rig in ("normalized","native")}
    peaks={}
    same=0
    for r in rows:
        k=r["case_id"]
        def load(p,record):
            f=p/"motions"/(k+".npz")
            check(sha256(f)==record["sha256"][k],"changed capture")
            return read_npz(f)
        x,y=load(base,a),load(again,b)
        check(np.array_equal(x["rest"],y["rest"]) and
              (r.get("turn",1)>1 or np.array_equal(x["past"],y["past"])),"different rig or history")
        n=r["future_frames"]
        check(x["native"].shape==y["native"].shape==(n,201),"duration")
        same+=int(np.array_equal(x["native"],y["native"]))
        def xyz(z):
            return decode201(z["native"],z["rest"])["joints"].astype(np.float64)
        ds=np.linalg.norm(xyz(x)-xyz(y),axis=-1)*1000
        check(np.isfinite(ds).all(),"nonfinite joint error")
        peaks[k]=float(ds.max())
        for rig,changes in changed.items():
            before,after=(t["scores"][rig][k] for t in (a,b))
            check(before.keys()==after.keys() and "continuous_success" in after and "seam_ok" in after,
                  "different scoring fields")
            for name in flags:
                if name in before and before[name]!=after[name]:
                    changes[name].append(dict(case=k,old=before[name],new=after[name]))
    stats=np.percentile(list(peaks.values()),[50,95,100]).tolist()
    print("POSITION_MM",role,tag,len(peaks),same,stats,[(rig,k,len(v)) for rig,t in changed.items()
          for k,v in t.items() if v],flush=True)
    return dict(n=len(peaks),same=same,mm=stats,worst=max(peaks,key=peaks.get),
                per_clip_peak_mm=peaks,changed=changed,reference=sha256(base/"serialized.json"))


def inspect(record=False):
    doc={}
    jobs=groups()
    check(sum(map(len,jobs.values()))==1504,"incomplete comparison")
    plan=cases()[0]
    for role in ROLES[-2:]:
        entry,identity,_=sources("centered",role)
        locked_output(role,"centered")
        d=root()/"restart"/role
        check(load_json(d/"identity.json")==load_json(identity) and
              load_json(d/"run.json")==stamp(d,identity,entry,plan),"restart identity")
        doc[role]={t:differences(role,t,r) for t,r in jobs.items()}
    p=root()/"restart/summary.json"
    if record:
        write(p,doc)
    check(load_json(p)==doc,"restart summary changed")
    print("RESTART_VERIFIED",sha256(p))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=(*ROLES[-2:],"summary"))
    parser.add_argument("--dry",action="store_true")
    args=parser.parse_args()
    if args.role=="summary":
        inspect(not args.dry)
    else:
        collect(args.role,args.dry)
