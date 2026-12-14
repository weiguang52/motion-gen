"""Post-selection diagnostic. Repeat the wave-then-rise chain across independent noise."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
from round1.codec import check,sha256
from round3.protocol import load_json,write
from round4.baselines import datasets
from round5.clean import digest
from round5.loopback import BASE,connection,verify_archive,service,request
from round5.recheck import from_npy
from round5.rig import rebase
from round7.metrics import evaluate
from .compare import ROLES,locked_output
from .data import root
from .surface import groups
from .crossed import sources, NOISE
from .loopback import fingerprint


SAMPLES=tuple(125021+i*10 for i in range(16))


def design():
    _,past=datasets()
    prior=groups()
    old={r["seed"] for rows in prior.values() for r in rows}
    old.update(NOISE)
    bases={}
    for r in prior["turns"]:
        if r["chain"].split("-")[1]=="1" and r["turn"]==1:
            pair=[v for v in prior["turns"] if v["chain"]==r["chain"]]
            a,b=pair
            check((a["action"],b["action"])==("wave_r","rise") and
                  a["future_frames"]==b["future_frames"]==75 and
                  b["seed"]==a["seed"]+1, "chain definition")
            bases.setdefault(a["prefix_id"],pair)
    check(len(bases)==8, "need eight prefixes")
    rows=[]
    for pid,pair in sorted(bases.items()):
        for seed in SAMPLES:
            chain=f"S{pid}-1-{seed}"
            for item in pair:
                t=item["turn"]
                check(seed+t-1 not in old,"noise overlap")
                rows.append(dict(item,case_id=chain+"-"+str(t),chain=chain,seed=seed+t-1))
    check(len(rows)==len({r["case_id"] for r in rows})==256,"replication design")
    return rows,past


def design_id():
    rows,_=design()
    return dict(code=sha256(Path(__file__)),base=BASE,digest=digest(rows),rows=rows)


def lock():
    folder=root()/"stability"
    path=folder/"design.json"
    data=design_id()
    if path.exists():
        check(load_json(path)==data,"changed stability design")
    else:
        folder.mkdir(exist_ok=False)
        write(path,data)
    print("CHAIN_LOCK",data["digest"],len(data["rows"]),sha256(path))


def get_data():
    rows,past=design()
    obj=load_json(root()/"stability/design.json")
    check(obj==design_id() and obj["rows"]==rows,"design changed")
    return rows,past


def run(trial,role,dry):
    import requests
    rows,past=get_data()
    check(os.environ["CUDA_VISIBLE_DEVICES"]=="1","only the private GPU")
    source=Path(os.environ["ORIG"])/"code"
    verify_archive(source)
    sys.path.insert(0,str(source))
    from serve.generate_server import GenerateRequest
    import serve.hymotion_backend
    entry,plan,fuse=sources(trial,role)
    identity=load_json(plan)
    locked_output(role,trial)
    print("REPLAY",trial,role,digest(rows),identity["adapter"],fuse,flush=True)
    if dry:
        return
    out=root()/"stability"/trial/role
    out.mkdir(parents=True,exist_ok=False)
    data=out/"motions"
    data.mkdir()
    scratch=root()/"tmp"/"stability"
    scratch.mkdir(exist_ok=True)
    os.environ["R8_FUSE"]=str(int(fuse))
    worker,hello=connection(role,out,source,True,entry=entry,scratch=scratch)
    try:
        check(hello["profile_launches"]==16,"missing CUDA graph")
        write(out/"startup.json",hello)
        server,thread,sock=service(worker,role)
        try:
            url="http://127.0.0.1:"+str(sock.getsockname()[1])+"/generate"
            scores=dict(native={},normalized={})
            hashes={}
            with requests.Session() as session:
                session.trust_env=False
                tails={}
                checks={}
                for i,r in enumerate(rows):
                    pid,k,n=r["prefix_id"],r["case_id"],r["future_frames"]
                    chain=r["chain"]
                    h=past[pid]
                    hist=h["hy"] if r["turn"]==1 else tails.pop(chain)
                    job=dict(text=r["prompt"],prefix=pid,seed=r["seed"],num_frames=n)
                    blob=request(session,url,job,{pid:{"hy":hist}},role,None,capture=True)
                    meta=blob["segment_meta"][0]
                    check(meta["adapter"]==identity["adapter"] and meta["history_origin"]
                        and meta["seed"]==r["seed"] and blob["text"]==[[r["prompt"]]]
                        and meta["prefix_frames"]==20, "mismatched chain")
                    rest=h["rest_joints"]
                    native,display,x,err=from_npy(blob,rest)
                    shown=rebase(hist,rest,display)[0]
                    scores["native"][k]=evaluate(np.concatenate((shown,native)),r,display,"turns")
                    scores["normalized"][k]=evaluate(np.concatenate((hist,x)),r,rest,"turns")
                    checks[k]=dict(start=fingerprint(hist),end=fingerprint(x[-20:]),fk_mm=err*1000.)
                    if r["turn"]==1:
                        tails[chain]=x[-20:].copy()
                    else:
                        check(checks[k]["start"]==checks[chain+"-1"]["end"],"broken chain")
                    path=data/(k+".npz")
                    with path.open("xb") as f:
                        np.savez(f,native=native,rest=display,past=shown)
                    hashes[k]=sha256(path)
                    if (i+1)%64==0:
                        print(role,i+1,"/",len(rows),flush=True)
                check(not tails and len(checks)==256, "unfinished chains")
            write(out/"results.json",dict(design=digest(rows),model=sha256(plan),trace=checks,
                  scores=scores,hashes=hashes,entry=sha256(entry),role=role,fused=fuse))
        finally:
            server.should_exit=True
            thread.join(12)
            sock.close()
            check(not thread.is_alive(),"shutdown")
    finally:
        worker.close()


def aggregate(rows,scores):
    check(len(rows)==256 and set(scores)=={x["case_id"] for x in rows},"missing cases")
    pairs=[rows[j:j+2] for j in range(0,len(rows),2)]
    seeds=[]
    joins=0
    wave=rise=turn=0
    for seed in SAMPLES:
        group=[pair for pair in pairs if pair[0]["seed"]==seed]
        check(len(group)==8 and len({a["prefix_id"] for a,b in group})==8,"unpaired noise")
        count=0
        for a,b in group:
            check(a["chain"]==b["chain"] and a["turn"]==1 and b["turn"]==2,"turn order")
            x,y=scores[a["case_id"]],scores[b["case_id"]]
            wave+=int(x["continuous_success"])
            rise+=int(y["continuous_success"])
            count+=int(x["continuous_success"] and y["continuous_success"])
            joins+=int(x["seam_ok"])+int(y["seam_ok"])
            turn+=int(y["yaw_max_deg"]>90.)
        seeds.append(count)
    return dict(chains=sum(seeds),wave=wave,rise=rise,joins=joins,yaw90=turn,per_seed=seeds,
                all8=seeds.count(8),none=seeds.count(0))


def read(trial,role,rows,past):
    entry,plan,fuse=sources(trial,role)
    loc=root()/"stability"/trial/role
    path=loc/"results.json"
    d=load_json(path)
    check(d["role"]==role and d["entry"]==sha256(entry) and d["model"]==sha256(plan) and
          d["design"]==digest(rows) and d["fused"]==fuse,"mismatched service")
    for r in rows:
        k=r["case_id"]
        check(d["hashes"][k]==sha256(loc/"motions"/(k+".npz")),"response changed")
        ref=fingerprint(past[r["prefix_id"]]["hy"]) if r["turn"]==1 else d["trace"][r["chain"]+"-1"]["end"]
        check(d["trace"][k]["start"]==ref,"chain mismatch")
    return dict(stats={k:aggregate(rows,s) for k,s in d["scores"].items()},
                source=sha256(path),startup=sha256(loc/"startup.json"))


def delta(a,b):
    # Paired by independent noise, with sources and wording held fixed.
    d=np.asarray(b,dtype=float)-np.asarray(a,dtype=float)
    check(d.shape==(16,),"noise sample")
    ix=np.random.default_rng(6941).integers(0,16,size=(5000,16))
    return dict(pp=float(d.mean()*12.5),ci=np.percentile(d[ix].mean(1)*12.5,[2.5,97.5]).tolist())


def summary(record=False):
    rows,past=get_data()
    result={}
    for trial,roles in (("centered",ROLES),("http",ROLES[-2:])):
        for role in roles:
            key=role if trial=="centered" else "initial_"+role
            result[key]=read(trial,role,rows,past)
            print(key,result[key]["stats"]["normalized"],flush=True)
    paired={}
    for key in ROLES[-2:]:
        arms={"r6":key.replace("r8","r6"),"r7":key.replace("r8","r7"),"initial":"initial_"+key}
        def hits(k):
            return result[k]["stats"]["normalized"]["per_seed"]
        paired[key]={ctrl:delta(hits(v),hits(key)) for ctrl,v in arms.items()}
    out=root()/"stability"
    data=dict(design=sha256(out/"design.json"),roles=result,change=paired)
    p=out/"summary.json"
    if record:
        write(p,data)
    check(load_json(p)==data,"unstable scores")
    print("STABILITY_OK",sha256(p),paired)
    return data


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("op",choices=("lock","run","summary"))
    p.add_argument("--trial",choices=("http","centered"),default="http")
    p.add_argument("--role",choices=ROLES)
    p.add_argument("--dry",action="store_true")
    a=p.parse_args()
    if a.op=="lock":
        lock()
    elif a.op=="summary":
        summary(True)
    else:
        check(a.role is not None,"missing role")
        run(a.trial,a.role,a.dry)
