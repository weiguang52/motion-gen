"""Check cold/hot, process restart, exact repetitions and paired latencies."""
from pathlib import Path
import json
import numpy as np
from round1.codec import check,sha256
from round3.protocol import load_json,write
from round5.clean import digest
from round5.loopback import cases,BASE
from round7.learn import SEEDS
from .paths import root
from .binding import recipe


def read(role,folder,rows):
    p=root()/folder/role
    s=load_json(p/"summary.json")
    config=load_json(p/"identity.json")
    startup=load_json(p/"startup.json")
    check(s["base"]==BASE and startup["profile_launches"]==16 and startup["fps"]==30
          and s["timing"]==sha256(p/"timing.jsonl") and s["startup"]==sha256(p/"startup.json")
          and s["plan"]==digest(rows) and rows==load_json(p/"plan.json")
          and config["role"]==role and config["compute_frames"] == (200 if role.startswith("r11_") else 360)
          and config["fused"] and config["code"]==recipe()
          and config["lock"]==sha256(root()/"selection.json"),"invalid runtime")
    body=[json.loads(s) for s in (p/"timing.jsonl").read_text().splitlines()]
    check(len(body)==160,"timing coverage")
    for i,r in enumerate(body):
        a=rows[i//2]
        info=r["meta"]
        check(r["hit"]==info["text_cache_hit"]==bool(i%2) and not info["response_cache"]
              and info["history_origin"] and info["adapter"]==config["adapter"]
              and info["guidance_scale"]==5 and info["dtype"]=="fp32" and
              info["model_forward_calls"]==info["graph_replays"]==info["sampling_steps"]==16
              and r["frames"]==a["num_frames"] and r["seed"]==a["seed"]
              and r["motion_hash"]==body[i^1]["motion_hash"] and np.isfinite(r["ms"]) and r["ms"]>0.,
              "noncanonical benchmark")
    time=np.array([r["ms"] for r in body]).reshape(-1,2)
    return time,[r["motion_hash"] for r in body[::2]],config["adapter"],s


def paired(x):
    rng=np.random.default_rng(96013)
    stats=np.median(x[rng.integers(0,len(x),size=(5000,len(x)))],1)
    return dict(n=len(x),median=np.median(x,0).tolist(),
                ci=np.percentile(stats,[2.5,97.5],axis=0).T.tolist())


def run():
    rows=cases()[0]
    n=np.array([r["num_frames"] for r in rows])
    out={}
    for seed in SEEDS:
        measurements={}
        variants={}
        for v,folder in [(10,"fresh"),(11,"http")]:
            role=f"r{v}_{seed}"
            first,a,model,s=read(role,folder,rows)
            again,b,m,t=read(role,"restart",rows)
            check(m==model,"different restart")
            measurements[v]=[first,again]
            variants[role]=dict(hash_matches=sum(i==j for i,j in zip(a,b)),
                        first=s["stats"],repeat=t["stats"],model=m)
        diffs={}
        for k,i in enumerate(("first","repeat")):
            a=measurements[11][k]-measurements[10][k]
            diffs[i]={str(seconds):paired(a[n==seconds] if seconds else a) for seconds in (0,90,180)}
        out[str(seed)]=dict(stats=variants,delta=diffs)
        for k,v in variants.items():
            print(k,v["hash_matches"],[round(v[t][s]["latency_ms"][0],2)
                  for t in ("first","repeat") for s in ("0_cold","0_hot")])
        print("PAIRED",seed,[diffs[k]["0"] for k in ("first","repeat")])
    write(root()/"performance.json",dict(code=sha256(Path(__file__)),plan=digest(rows),
          columns=["cold","hot"],runs=out))


if __name__=="__main__":
    run()
