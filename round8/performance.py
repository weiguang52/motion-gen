"""Run before emitting supplementary service scores. Never choose weights from timing."""
import json
import numpy as np

from round1.codec import check,sha256
from round3.protocol import load_json
from round5.clean import digest
from round5.loopback import BASE
from .center import identity
from .data import root


def inspect(trial,role):
    p=root()/trial/role
    spec=load_json(p/"identity.json")
    full=load_json(p/"summary.json")
    init=load_json(p/"startup.json")
    cases=load_json(p/"plan.json")
    rows=[json.loads(s) for s in (p/"timing.jsonl").read_text().splitlines()]
    check(len(rows)==160 and len(cases)==80 and full["plan"]==digest(cases)
        and full["variant"]==spec["role"]==role and full["base"]==BASE
        and full["startup"]==sha256(p/"startup.json") and full["timing"]==sha256(p/"timing.jsonl"),
        "wrong timing table")
    check(init["profile_launches"]==16 and len(init["probes"])>=4,"graph evidence")
    error=max(x["max_mm"] for d in init["probes"] for k,x in d.items() if k!="seed")
    check(error<1.,"excessive drift")
    for i,(a,b) in enumerate(zip(rows[::2],rows[1::2])):
        c=cases[i]
        check(not a["hit"] and b["hit"] and a["motion_hash"]==b["motion_hash"]
              and a["frames"]==b["frames"]==c["num_frames"] and a["seed"]==b["seed"]==c["seed"],
              "cache pair broke parity")
        for row in (a,b):
            m=row["meta"]
            check(m["text_cache_hit"]==row["hit"] and not m["response_cache"] and
                m["graph_replays"]==m["model_forward_calls"]==m["sampling_steps"]==16 and
                m["dtype"]=="fp32" and m["guidance_scale"]==5 and
                m["adapter"]==spec["adapter"] and row["ms"]>0,"service protocol")
    times={}
    for field,hit in (("hot",True),("cold",False)):
        subset=[v for v in rows if v["hit"]==hit]
        observed=np.percentile([v["ms"] for v in subset],[50,95])
        declared=full["stats"]["0_"+field]["latency_ms"]
        check(np.allclose(observed,declared,atol=1.e-6,rtol=0.),"wrong summary")
        times[field]=observed.tolist()
    if trial!="http":
        check(spec["innovation"]==identity() and spec["fused"] and
              spec["short"]==(trial=="perf_fusion"),"unexpected build")
    return dict(source=full["timing"],adapter=spec["adapter"],plan=full["plan"],
                ms=times,max_mm=error,startup=init["startup_s"])


def check_fusion():
    a,b=[inspect(tag,"r8_20261213") for tag in ("http","perf_fusion")]
    check(a["plan"]==b["plan"] and a["adapter"]==b["adapter"],"changed timing control")
    check(all(b["ms"][k][0]<a["ms"][k][0] for k in ("cold","hot")),
          "no paired speed benefit; leave the original active")
    print("PERF_GATE",a["ms"],b["ms"],b["max_mm"])


if __name__=="__main__":
    check_fusion()
