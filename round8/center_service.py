"""Fresh directories for the paired prior experiment, never overwrite R8/default."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
from round1.codec import check, sha256
from round3.protocol import load_json, write
from round5.clean import digest
from round5.loopback import BASE, verify_archive, cases, benchmark
from round6.config import output
from round7.protocol import locked
from .center import identity as innovation
from .data import root
from .loopback import replay


def run(role, trial, dry, fuse=False, timing_only=False):
    check(role in ("r8_20261213", "r8_20261214"),"wrong role")
    check(trial.isidentifier() and trial not in ("http","raw"),"new folder required")
    check(timing_only == (trial!="centered"), "trial design")
    os.environ["R8_FUSE"] = str(int(fuse))
    source = Path(os.environ["ORIG"])/"code"
    count = verify_archive(source)
    sys.path.insert(0,str(source))
    from serve.generate_server import GenerateRequest, _hymotion_request
    from serve.hymotion_backend import HYMotionBackend
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="1" and trial.isidentifier(),"isolated GPU only")
    probe = _hymotion_request(GenerateRequest(text="A person rises.",num_frames=75,use_cache=False))
    check(probe["num_frames"]==75 and not probe["use_cache"],"wrong 2.5s contract")
    rows, past = cases()
    plan, key = role.split("_")
    check(plan=="r8","wrong variant")
    name = "r6_"+key
    old = output()/key/"palm"/"anchored"/name
    check(rows==load_json(old/"plan.json"),"timing plan changed")
    from .field import weights
    from .sample import recipe
    _, meta=weights(int(key),"cpu")
    code=recipe()
    code.update({n:sha256(Path(__file__).with_name(n+".py"))
                 for n in ("worker","graph","loopback","entry")})
    identity=dict(innovation=innovation(),fused=fuse,short=timing_only,adapter=meta["sha256"],role=role,code=code,
                  evidence=sha256(root()/"calibration.npz"))
    print("ARCHIVE",BASE,count,"plan",digest(rows),identity["adapter"])
    locked()
    if dry:
        return
    if not timing_only:
        dev = load_json(root()/"paired_dev.json")
        check(dev["pass_gate"] and dev["code"]==innovation(),"unverified prior")
    out = root()/trial/role
    out.mkdir(exist_ok=False,parents=True)
    write(out/"identity.json",identity)
    write(out/"plan.json",rows)
    scratch=root()/"tmp"/("center_fused" if fuse else "center")
    scratch.mkdir(exist_ok=True,parents=True)
    logs = benchmark(role,out,rows,past,source,True,entry=Path(__file__).with_name("center_entry.py"),
                     scratch=scratch,replay=(lambda *args:None) if timing_only else replay)
    ready=load_json(out/"startup.json")
    check(len(ready["probes"])>=4 and all(
          p.get("merged_vs_compiled",p.get("unmerged_vs_compiled"))["max_mm"] < 1.
          for p in ready["probes"]),"input parity failed")
    table = {}
    for n in (90,180,0):
        for hit in (False,True):
            sub = [r for r in logs if (not n or r["frames"]==n) and r["hit"]==hit]
            check(len(sub)==(40 if n else 80),"incomplete timing")
            table[str(n)+("_hot" if hit else "_cold")] = dict(n=len(sub),
                     latency_ms=np.percentile([r["ms"] for r in sub],[50,95]).tolist())
    write(out/"summary.json",dict(base=BASE, files=count, plan=digest(rows),variant=role,
            stats=table, timing=sha256(out/"timing.jsonl"), startup=sha256(out/"startup.json")))
    print("HTTP_COMPLETE",role,table,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role")
    p.add_argument("--trial",default="centered")
    p.add_argument("--fuse",action="store_true")
    p.add_argument("--timing-only",action="store_true")
    p.add_argument("--dry",action="store_true")
    args = p.parse_args()
    run(args.role,args.trial,args.dry,args.fuse,args.timing_only)
