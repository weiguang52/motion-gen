"""Fresh paired latency repeat. Preserve all primary measurements and both orderings."""
import argparse,json,os,sys
from pathlib import Path
import numpy as np

from round1.codec import check,sha256
from round3.protocol import load_json,write
from round5.clean import digest
from round5.loopback import BASE,benchmark,cases,verify_archive
from .compare import locked_output
from .crossed import sources
from .data import root

ORDER=("r7_20261213","r8_20261213","r8_20261214","r7_20261214")


def repeat(role,dry):
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="1","only the private GPU")
    source=Path(os.environ["ORIG"])/"code"
    verify_archive(source)
    sys.path.insert(0,str(source))
    from serve.generate_server import GenerateRequest
    import serve.hymotion_backend
    entry,identity,fused=sources("centered",role)
    _,original=locked_output(role,"centered")
    rows,past=cases()
    check(original["plan"]==digest(rows) and rows==load_json(identity.parent/"plan.json"),"changed plan")
    print("REPEAT",BASE,role,fused,original["plan"],flush=True)
    if dry:
        return
    folder=root()/"timing_repeat"
    check(all((folder/k/"repeat.json").exists() for k in ORDER[:ORDER.index(role)]),"changed order")
    out=folder/role
    out.mkdir(exist_ok=False,parents=True)
    scratch=root()/"tmp"/"repeat"
    scratch.mkdir(exist_ok=True)
    os.environ["R8_FUSE"]=str(int(fused))
    responses=benchmark(role,out,rows,past,source,True,entry=entry,scratch=scratch,replay=lambda *args:None)
    check(len(responses)==160,"incomplete requests")
    write(out/"repeat.json",dict(role=role,plan=digest(rows),code=sha256(Path(__file__)),
          startup=sha256(out/"startup.json"),observed=sha256(out/"timing.jsonl"),
          model=sha256(identity),entry=sha256(entry),base=BASE,fused=fused))


def read(role,plan):
    p=root()/"timing_repeat"/role
    entry,identity,fused=sources("centered",role)
    startup=load_json(p/"startup.json")
    check(load_json(p/"repeat.json")==dict(role=role,plan=digest(plan),code=sha256(Path(__file__)),
          startup=sha256(p/"startup.json"),observed=sha256(p/"timing.jsonl"),model=sha256(identity),
          entry=sha256(entry),base=BASE,fused=fused) and startup["profile_launches"]==16,
          "changed repeat or missing graph")
    def read_lines(path):
        rows=[json.loads(s) for s in (path/"timing.jsonl").read_text().splitlines()]
        check(len(rows)==160,"incomplete timing")
        return rows
    body=read_lines(p)
    first=read_lines(identity.parent)
    model=load_json(identity)["adapter"]
    for i,r in enumerate(body):
        a=plan[i//2]
        info=r["meta"]
        check(r["hit"]==info["text_cache_hit"]==bool(i%2) and not info["response_cache"] and
              info["history_origin"] and info["adapter"]==model and info["guidance_scale"]==5 and
              info["model_forward_calls"]==info["graph_replays"]==info["sampling_steps"]==16 and
              info["dtype"]=="fp32" and r["frames"]==a["num_frames"] and r["seed"]==a["seed"] and
              r["motion_hash"]==body[i^1]["motion_hash"] and np.isfinite(r["ms"]) and r["ms"]>0,
              "different latency protocol")
    return np.array([r["ms"] for r in body]).reshape(-1,2),sum(
        x["motion_hash"]==y["motion_hash"] for x,y in zip(first,body))


def summary(record=False):
    plan=cases()[0]
    data={}
    times={}
    for role in ORDER:
        times[role],same=read(role,plan)
        data[role]=dict(cold=np.percentile(times[role][:,0],[50,95]).tolist(),
                        hot=np.percentile(times[role][:,1],[50,95]).tolist(),on_relaunch=same)
    medians={}
    for key in ORDER[1:3]:
        a=times[key.replace("r8_","r7_")]
        medians[key]=np.median(times[key]-a,axis=0).tolist()
    path=root()/"timing_repeat/summary.json"
    doc=dict(source=sha256(Path(__file__)),plan=digest(plan),order=list(ORDER),stats=data,median_delta=medians)
    if record:
        write(path,doc)
    check(load_json(path)==doc,"latency evidence mismatch")
    print("REPEAT_TIMES",data,medians)
    return doc


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("role",choices=ORDER+("summary",))
    p.add_argument("--dry",action="store_true")
    a=p.parse_args()
    if a.role=="summary":
        summary(not a.dry)
    else:
        repeat(a.role,a.dry)
