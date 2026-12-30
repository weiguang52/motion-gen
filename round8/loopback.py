"""End-to-end private loopback test including self-fed, independent HTTP requests."""
import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import sys

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round4.baselines import PROTOCOL, datasets
from round5.clean import digest
from round5.loopback import BASE, verify_archive, cases, benchmark
from round5.recheck import from_npy
from round5.rig import rebase
from round6.config import output
from .data import root
from round7.metrics import evaluate
from round7.protocol import locked


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype="<f4").tobytes()).hexdigest()


def replay(session,url,request,role,past,dest):
    sets, _ = datasets()
    novel = locked()
    jobs = dict(**novel,swap=sets["swap"])
    check(role.startswith("r8_"),"R8 only")
    jobs["primary"] = [r for r in sets["primary"] if r["prefix_id"]]
    identity = load_json(dest/"identity.json")
    for tag, rows in jobs.items():
        out = dest/tag
        storage = out/"motions"
        storage.mkdir(parents=True)
        checks, mesh, chains = {}, {}, {}
        by_rig = {"normalized":{}, "native":{}}
        for i,r in enumerate(rows):
            key,pid,n = r["case_id"],r["prefix_id"],r["future_frames"]
            h = past[pid]
            study = h["rest_joints"]
            hist = h["hy"]
            previous = None
            if r.get("turn",1)>1:
                last, previous, hist = chains[r["chain"]]
                check(r["turn"]==last+1, "out-of-order continuation")
            check(hist.shape==(20,201) and np.isfinite(hist).all(),"invalid history")
            row = dict(text=r["prompt"],num_frames=n,seed=r["seed"],prefix=pid)
            resp = request(session,url,row,{pid:{"hy":hist}},role,hit=None,capture=True)
            info = resp["segment_meta"][0]
            check(info["history_origin"] and info["seed"]==r["seed"] and resp["text"]==[[r["prompt"]]]
                  and info["adapter"]==identity["adapter"] and info["prefix_frames"]==20, "response identity")
            native, display, normalized, err = from_npy(resp,study)
            shown = rebase(hist,study,display)[0]
            # Only the received NPY rotations and translation may condition the next call.
            if tag=="turns":
                chains[r["chain"]] = (r["turn"],key,normalized[-20:].copy())
            for name,prev,chunk,rig in (("native",shown,native,display),("normalized",hist,normalized,study)):
                by_rig[name][key] = evaluate(np.concatenate((prev,chunk)),r,rig,tag)
            mesh[key] = dict(frames=n, task=r.get("condition",r["action"]), fk_mm=err*1000,
                  previous=previous, input_hash=fingerprint(hist),tail_hash=fingerprint(normalized[-20:]),
                  intent=info["intent"], **{k:info[k] for k in ("future_mesh_min_m","past_mesh_min_m",
                              "shift_m","mesh_low_5","mesh_low_1","mesh_low_10","mesh_median_m")})
            if previous is not None:
                check(mesh[previous]["tail_hash"]==mesh[key]["input_hash"],"history re-encoding mismatch")
            path = storage/(key+".npz")
            with path.open("xb") as f:
                np.savez(f,native=native,rest=display,past=shown)
            checks[key] = sha256(path)
            if (i+1)%60==0:
                print("REPLAY",role,tag,i+1,len(rows),flush=True)
        check(len(checks)==len(rows),"incomplete responses")
        write(out/"serialized.json",dict(protocol=PROTOCOL,variant=role,eval_set=digest(rows),
                 sha256=checks,scores=by_rig,mesh=mesh,fk_max_mm=max(m["fk_mm"] for m in mesh.values())))
        for name, scores in by_rig.items():
            summary = Counter()
            for r in rows:
                v = scores[r["case_id"]]
                summary[r.get("condition",r["action"])] += int(v["continuous_success"])
                summary["seams"] += int(v["seam_ok"])
            print("VERIFIED",role,tag,name,summary,flush=True)

def run(role, trial, dry):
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
    identity=dict(adapter=meta["sha256"],role=role,code=code,
                  evidence=sha256(root()/"calibration.npz"))
    print("ARCHIVE",BASE,count,"plan",digest(rows),identity["adapter"])
    locked()
    if dry:
        return
    out = root()/trial/role
    out.mkdir(exist_ok=False,parents=True)
    write(out/"identity.json",identity)
    write(out/"plan.json",rows)
    logs = benchmark(role,out,rows,past,source,True,entry=Path(__file__).with_name("entry.py"),
                     scratch=root()/"tmp",replay=replay)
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
    p.add_argument("--trial",default="http")
    p.add_argument("--dry",action="store_true")
    args = p.parse_args()
    run(args.role,args.trial,args.dry)
