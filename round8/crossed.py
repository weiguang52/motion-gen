"""Post-selection diagnostic. Cross all four side commands with the same eight sources."""
import argparse
from collections import defaultdict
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
from round7.compare import pair_ci
from round7.metrics import evaluate
from .compare import ROLES,locked_output
from .data import root,records
from .surface import groups

PHRASES={
    "wave":("A person raises their {s} hand and waves it from side to side.",
            "A person waves hello several times with their {s} hand."),
    "point":("A person points to the {s} using their {s} hand.",
             "A person extends their {s} arm to point toward the {s}.")
}
NOISE=(67213,68491)


def design():
    sets,past=datasets()
    prior=groups()
    series=defaultdict(set)
    seen=set()
    for r in sets["primary"]:
        if not r["prefix_id"]:
            continue
        series[r["group"]].add(r["prefix_id"])
        if r["action"].endswith(("_l","_r")):
            seen.add(r["group"])
    check(len(series)==8 and all(len(p)==5 for p in series.values()) and len(seen)==4,
          "wrong frozen split")
    previous={r["prompt"].lower() for seq in prior.values() for r in seq}
    captions={s.lower() for s in records()[1]}
    check(not set(NOISE).intersection(r["seed"] for seq in prior.values() for r in seq),
          "old seed")
    rows=[]
    for group,pids in sorted(series.items()):
        pid=sorted(pids)[1]
        check(pid not in {r["prefix_id"] for r in prior["novel"]},"reused novel history")
        for suffix,side in (("r","right"),("l","left")):
            for motion,forms in PHRASES.items():
                name=motion+"_"+suffix
                for ix,pattern in enumerate(forms):
                    prompt=pattern.format(s=side)
                    check(prompt.lower() not in previous|captions,"reused sentence")
                    for n in (90,180):
                        for seed in NOISE:
                            k=f"{pid}-{name}-{ix}-{n}-{seed}"
                            rows.append(dict(case_id=k,action=name,prompt=prompt,condition="express",
                                seed=seed,prefix_id=pid,group=group,original_group=group in seen,
                                future_frames=n,wording=ix))
    check(len({r["case_id"] for r in rows})==len(rows)==256, "incomplete cross")
    return rows,past


def lock():
    rows,_=design()
    folder=root()/"crossed"
    path=folder/"design.json"
    obj=dict(code=sha256(Path(__file__)),base=BASE,digest=digest(rows),rows=rows)
    if path.exists():
        check(load_json(path)==obj,"cross design changed")
    else:
        folder.mkdir(exist_ok=False)
        write(path,obj)
    print("SIDE_LOCK",obj["digest"],len(rows),sha256(path))


def sources(trial,role):
    project=Path(__file__).resolve().parents[1]
    # R7's frozen bridge is also used for the already selected R6 palm arm.
    if not role.startswith("r8_"):
        from .data import parent
        plan=parent()/"http"/role/"identity.json"
        return project/"round7/entry.py",plan,False
    plan=root()/trial/role/"identity.json"
    entry="center_entry.py" if trial=="centered" else "entry.py"
    return project/"round8"/entry,plan,load_json(plan).get("fused",False)


def get_data():
    obj=load_json(root()/"crossed/design.json")
    rows,past=design()
    check(obj["code"]==sha256(Path(__file__)) and obj["digest"]==digest(rows)
          and obj["rows"]==rows and obj["base"]==BASE,"changed additional test")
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
    out=root()/"crossed"/trial/role
    out.mkdir(parents=True,exist_ok=False)
    data=out/"motions"
    data.mkdir()
    scratch=root()/"tmp"/"crossed"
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
                for i,r in enumerate(rows):
                    pid,k,n=r["prefix_id"],r["case_id"],r["future_frames"]
                    h=past[pid]
                    job=dict(text=r["prompt"],prefix=pid,seed=r["seed"],num_frames=n)
                    blob=request(session,url,job,past,role,None,capture=True)
                    meta=blob["segment_meta"][0]
                    check(meta["adapter"]==identity["adapter"] and meta["history_origin"]
                        and meta["seed"]==r["seed"] and blob["text"]==[[r["prompt"]]]
                        and meta["prefix_frames"]==20,"wrong response")
                    rest=h["rest_joints"]
                    native,display,x,_=from_npy(blob,rest)
                    shown=rebase(h["hy"],rest,display)[0]
                    scores["native"][k]=evaluate(np.concatenate((shown,native)),r,display,"primary")
                    scores["normalized"][k]=evaluate(np.concatenate((h["hy"],x)),r,rest,"primary")
                    path=data/(k+".npz")
                    with path.open("xb") as f:
                        np.savez(f,native=native,rest=display,past=shown)
                    hashes[k]=sha256(path)
                    if (i+1)%64==0:
                        print(role,i+1,"/",len(rows),flush=True)
            write(out/"results.json",dict(design=digest(rows),model=sha256(plan),
                  scores=scores,hashes=hashes,entry=sha256(entry),role=role,fused=fuse))
        finally:
            server.should_exit=True
            thread.join(12)
            sock.close()
            check(not thread.is_alive(),"shutdown")
    finally:
        worker.close()


def summarize(trial):
    rows,_=get_data()
    results={}
    scores={}
    folder=root()/"crossed"/trial
    for role in ROLES:
        entry,plan,fuse=sources(trial,role)
        d=folder/role
        doc=load_json(d/"results.json")
        check(doc["model"]==sha256(plan) and doc["entry"]==sha256(entry) and
              doc["design"]==digest(rows) and doc["role"]==role and doc["fused"]==fuse,
              "mixed diagnostics")
        for r in rows:
            k=r["case_id"]
            check(doc["hashes"][k]==sha256(d/"motions"/(k+".npz")),"corrupt motion")
        scores[role]=doc["scores"]["normalized"]
        def item(batch):
            def count(rig,field):
                return sum(int(doc["scores"][rig][r["case_id"]][field]) for r in batch)
            return dict(n=len(batch),passed=count("normalized","continuous_success"),
                        displayed=count("native","continuous_success"),
                        joins=count("normalized","seam_ok"),
                        fast=sum(int(scores[role][r["case_id"]]["angular_peak"]>740) for r in batch))
        sub={"total":item(rows)}
        for field in ("action","future_frames","wording","original_group","prefix_id","seed"):
            sub[field]={str(v):item([r for r in rows if r[field]==v])
                        for v in sorted({r[field] for r in rows})}
        results[role]=dict(stats=sub,source=sha256(d/"results.json"))
        print(role,sub["total"],[v["passed"] for v in sub["action"].values()])
    ci={role:{prev:pair_ci(rows,scores[prev+role[2:]],scores[role],None)
              for prev in ("r6","r7")} for role in ROLES[-2:]}
    write(folder/"summary.json",dict(roles=results,ci=ci,design=digest(rows),
          lock=sha256(root()/"crossed/design.json"),trial=trial))
    print("TRANSFER",ci)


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
        summarize(a.trial)
    else:
        check(a.role is not None,"missing role")
        run(a.trial,a.role,a.dry)
