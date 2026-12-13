"""Round 9 paired, one-pass private loopback. Only real exported responses feed later requests."""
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
from round7.surface import groups
from round8 import crossed,stability
from round8.data import root as prior
from .binding import verified,recipe


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x,dtype="<f4").tobytes()).hexdigest()


def roster():
    base=groups()
    check({tag:len(rows) for tag,rows in base.items()}==dict(primary=600,swap=600,novel=192,turns=112),
          "frozen roster")
    return {k:base[k] for k in ("novel","turns","swap","primary")} | {
            "crossed":crossed.get_data()[0],"stability":stability.get_data()[0]}


def replay(session,url,request,role,past,dest):
    jobs=roster()
    check(role.startswith("r9_"),"R9 only")
    identity = load_json(dest/"identity.json")
    for tag, rows in jobs.items():
        category={'crossed':'primary','stability':'turns'}.get(tag,tag)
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
            if category=="turns":
                chains[r["chain"]] = (r["turn"],key,normalized[-20:].copy())
            for name,prev,chunk,rig in (("native",shown,native,display),("normalized",hist,normalized,study)):
                by_rig[name][key] = evaluate(np.concatenate((prev,chunk)),r,rig,category)
            mesh[key] = dict(frames=n, task=r.get("condition",r["action"]), fk_mm=err*1000,
                  previous=previous, input_hash=fingerprint(hist),tail_hash=fingerprint(normalized[-20:]),
                  intent=info["intent"], **{k:info[k] for k in ("future_mesh_min_m","past_mesh_min_m",
                              "shift_m","mesh_low_5","mesh_low_1","mesh_low_10","mesh_median_m")})
            if previous is not None:
                check(mesh[previous]["tail_hash"]==mesh[key]["input_hash"],"history re-encoding mismatch")
            check(Path(key).name==key,"non-local case name")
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


def run(role,trial,dry):
    check(role in ("r9_20261213","r9_20261214","r8_20261213","r8_20261214"),"unexpected role")
    check(trial in ("http","fresh","restart"),"immutable suite")
    variant,key=role.split("_")
    primary=trial=="http"
    check(not primary or variant=="r9","the previous response archive is immutable")
    check(trial!="fresh" or variant=="r8","paired fresh control")
    os.environ["R8_FUSE"]="1"
    source=Path(os.environ["ORIG"])/"code"
    count=verify_archive(source)
    sys.path.insert(0,str(source))
    from serve.generate_server import GenerateRequest,_hymotion_request
    import serve.hymotion_backend
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="1","isolated research GPU only")
    probe=_hymotion_request(GenerateRequest(text="A person rises.",num_frames=75,use_cache=False))
    check(probe["num_frames"]==75 and not probe["use_cache"],"unexpected duration contract")
    rows,past=cases()
    old=output()/key/"palm"/"anchored"/("r6_"+key)
    check(rows==load_json(old/"plan.json"),"timing plan changed")
    if variant=="r9":
        entry=Path(__file__).with_name("entry.py")
        _,meta=verified(int(key))
    else:
        from round8.episode import weights
        entry=Path(__file__).resolve().parents[1]/"round8/center_entry.py"
        _,meta=weights(int(key),"cpu")
        ref=load_json(prior()/"centered"/role/"identity.json")
        check(ref["adapter"]==meta["sha256"] and ref["fused"],"wrong R8")
    spec=load_json(root()/"selection.json")
    check(spec["roster"]=={k:digest(v) for k,v in roster().items()},"different tasks")
    identity=dict(fused=True,adapter=meta["sha256"],role=role,code=recipe(),trial=trial,
                  entry=sha256(entry),evidence=sha256(prior()/"calibration.npz"),
                  lock=sha256(root()/"selection.json"))
    print("ARCHIVE",BASE,count,"plan",digest(rows),identity["adapter"],flush=True)
    if dry:
        return
    if primary:
        solo=load_json(root()/"bypass"/key/"summary.json")
        check(solo["model"]==identity["adapter"] and solo["equal"]==160 and solo["semantic"]==110,
              "no-prefix regression")
    out=root()/trial/role
    out.mkdir(parents=True,exist_ok=False)
    write(out/"identity.json",identity)
    write(out/"plan.json",rows)
    scratch=root()/"tmp"/"compiled"
    scratch.mkdir(parents=True,exist_ok=True)
    logs=benchmark(role,out,rows,past,source,True,entry=entry,scratch=scratch,
                   replay=replay if primary else lambda *a:None)
    ready=load_json(out/"startup.json")
    check(ready["profile_launches"]==16 and len(ready["probes"])>=4 and all(
          p.get("merged_vs_compiled",p.get("unmerged_vs_compiled"))["max_mm"]<1.
          for p in ready["probes"]),"wrong step count or capture drift")
    table={}
    for n in (90,180,0):
        for hit in (False,True):
            sub=[r for r in logs if (not n or r["frames"]==n) and r["hit"]==hit]
            check(len(sub)==(40 if n else 80),"incomplete timing")
            table[str(n)+("_hot" if hit else "_cold")]=dict(n=len(sub),
                    latency_ms=np.percentile([r["ms"] for r in sub],[50,95]).tolist())
    write(out/"summary.json",dict(base=BASE,files=count,plan=digest(rows),variant=role,
              stats=table,timing=sha256(out/"timing.jsonl"),startup=sha256(out/"startup.json")))
    print("HTTP_COMPLETE",role,table,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("role")
    parser.add_argument("--trial",default="http")
    parser.add_argument("--dry",action="store_true")
    args=parser.parse_args()
    run(args.role,args.trial,args.dry)
