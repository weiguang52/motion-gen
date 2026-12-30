"""Matched terminal ablations. Each descent starts at its own saved real Euler proposal."""
import argparse
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import os
import sys

import numpy as np
import torch

from round1.codec import check, sha256
from round3.intent import CHANGE
from round3.protocol import load_json
from round4.geometry import relative
from round5.clean import digest
from round6.plane import rot
from round6.train import weights
from round7.sole import Sole, template
from round10.clearance import Correction
from round11.paths import device
from round12.plan import load
from round12.metrics import evaluate
from .audit import verified, motion
from .field import Endpoint
from .paths import root, prior, code, ROLES, record

# The same time parameter, SO(3) boundary and heading are present in
# the component ladder. A second block removes one term at a time.
LEVELS = ("contact", "window", "support", "settle", "sole", "palm", "surface", "gap")
ARMS = {"full": (), **{"no_"+k:(k,) for k in ("pace", *LEVELS)},
        **{"through_"+(LEVELS[i-1] if i else "bandwidth"):LEVELS[i:]
           for i in range(len(LEVELS)-1)}}


def pairs(role):
    path = root()/"ablation"/role
    live, main = verified(role)
    rows = [r for r in load()["rows"] if r["phase"]=="down"]
    saved = load_json(path/"responses.json")
    proof = load_json(path/"complete.json")
    check(saved["identity"]==main["identity"] and proof["jobs"]==digest(rows)
          and len(rows)==len(saved["rows"])==len(proof["trace"])==256
          and proof["responses"]==sha256(path/"responses.json") and
          proof["startup"]==sha256(path/"startup.json"), "unbound intervention")
    data = []
    for i, r in enumerate(rows):
        k = r["case_id"]
        origin, repeat = main["rows"][k], saved["rows"][k]
        z = motion(live,k,origin)
        ref = motion(path,k,repeat)
        check(origin["input"]==repeat["input"] and np.array_equal(z["history"],ref["history"])
              and origin["route"]==repeat["route"] and repeat["route"]["direction"]==1,
              "not the same commanded transition")
        diff = float(np.max(np.abs(z["native"]-ref["native"])))
        f = path/f"input_{i:04d}.npy"
        check(sha256(f)==proof["trace"][f.name], "changed trace")
        x = np.load(f, allow_pickle=False)
        check(x.shape==(361,201) and np.isfinite(x).all() and np.isfinite(diff), "bad trace")
        data.append((r,ref,x,diff))
    return data, [sha256(path/"complete.json"), sha256(live/"complete.json")]


def smooth():
    parent = Path(os.environ["ORIG"])/"code"/"serve"
    sys.path.insert(0,str(parent))
    try:
        import hymotion_gpu_post as post
        check(Path(post.__file__).resolve()==parent.resolve()/"hymotion_gpu_post.py", "wrong decoder")
        return post
    finally:
        sys.path.pop(0)


def decode(post, x, h, endpoint):
    # Same Gaussian Markley and SG(11,5) filters over the entire prefix+future.
    # The full mesh minimum cancels analytically when subtracting the single
    # history offset. Compare to the serialized reference on every replay.
    value = torch.cat((h, x),1)
    tr = post.smooth_translation(value[..., :3])
    q = post.smooth_rotations(value[...,3:135].unflatten(-1,(22,6)))[:,20:]
    display = endpoint.body.rest
    d = display[0,1]-endpoint.head.plane.rest[0,1]
    off = (tr[:,5:15,1]+d-h[:,5:15,1]).sort(dim=1).values[:,4:6].mean(1)
    p = tr[:,20:].clone()
    p[...,1] -= off[:,None]
    pose = torch.cat((p,q.flatten(-2)), -1)
    result = torch.cat((pose,relative(pose,display)),-1)
    levels = endpoint.body.low(endpoint.body.world(rot(result)))+p[...,1:2]+display[0,1]
    return result.cpu().numpy(), levels.cpu().numpy()


def summary(x):
    def count(k):
        return sum(bool(q[k]) for q in x)
    metrics = {}
    for region in ("hand","foot","body"):
        metrics[region] = dict(deep=count(region+"5"), late=count(region+"late"),
                worst_cm=round(100.*min(v[region] for v in x),4),
                mild=sum(v[region]<-.01 for v in x))
    return dict(n=len(x), task=count("task"), seam=count("seam"), seat=count("near"),
                deep=sum(r["foot5"] or r["hand5"] for r in x),
                late=sum(r["footlate"] or r["handlate"] for r in x),
                floating=count("floating"), **metrics)


def measure(row, z, result, lows):
    check(np.isfinite(lows).all(), "invalid projected surface")
    c = evaluate(np.concatenate((z["past"],result)),z["rest"],row,False)
    sample = dict(prefix=row["prefix"], task=c["task"], seam=c["seam"],
                  near=bool((abs(lows[-15:,2])<=.03).sum()>=12),
                  floating=bool((lows[-15:,:2].min(1)>.08).sum()>=12))
    for label, y in (("foot",lows[:,:2]),("hand",lows[:,4:]),("body",lows)):
        sample[label] = float(y.min())
        sample[label+"5"] = bool((y<-.05).any())
        sample[label+"late"] = bool((y[6:]<-.05).any())
    return sample


@torch.inference_mode()
def run(role, verify=False, quick=False, batch=2):
    device()
    cases, binding = pairs(role)
    post = smooth()
    seed = int(role.split("_")[1])
    parent = role.replace("r13_","r11_")
    clean = load_json(prior()/"diagnostics.json")["details"][parent]["sensitivity"]["prefix"]
    check(len(clean)==6, "clean histories changed")
    head,_ = weights(seed)
    ctrl = Endpoint(SimpleNamespace(head=head, sole=Sole(template()).cuda(),
                                    fingers=Correction().cuda()),"cuda")
    results = {tag:{} for tag in ARMS}
    logs = {}
    for n in (90,180):
        group = [v for v in cases if v[0]["n"]==n]
        check(len(group)==128, "duration coverage")
        if quick:
            group = group[:4]
        for i in range(0,len(group),batch):
            step = group[i:i+batch]
            t = torch.tensor(np.stack([x for _,_,x,_ in step]), device="cuda")
            h = torch.tensor(np.stack([z["history"] for _,z,_,_ in step]), device="cuda")
            length = torch.full((len(step),),n,device="cuda",dtype=torch.long)
            on, off = length>0, length<0
            for name, disabled in ARMS.items():
                out = ctrl.project(t[:,1:181],t[:,:1],length,off,on,off,on,on.long()*CHANGE,
                                   omit=disabled)
                pred, y = decode(post,out[:,:n],h,ctrl)
                for j,(row,z,trace,diff) in enumerate(step):
                    k = row["case_id"]
                    if name=="full":
                        logs[k] = dict(session=diff, exact=(diff==0.),
                           endpoint=float(np.abs(out[j].cpu().numpy()-trace[181:]).max()),
                           translation=float(np.abs(pred[j,:,:3]-z["native"][:,:3]).max()),
                           six=float(np.abs(pred[j,:,3:135]-z["native"][:,3:135]).max()),
                           fk=float(np.abs(pred[j,:,135:]-z["native"][:,135:]).max()))
                    results[name][k] = measure(row,z,pred[j],y[j])
            if i%32==0:
                print("COMPONENTS",role,n,i,len(logs),list(logs.values())[-1],flush=True)
    worst = {k:max(v[k] for v in logs.values()) for k in ("session","endpoint","translation","six","fk")}
    exact = sum(int(v["exact"]) for v in logs.values())
    print("PARITY",role,exact,worst)
    report = {}
    for name,d in results.items():
        total = summary(list(d.values()))
        subset = [v for v in d.values() if v["prefix"] in clean]
        report[name] = dict(all=total, clean=summary(subset) if subset else {})
        print(name,total["task"],total["foot"]["deep"],total["hand"]["deep"],total["deep"],
              report[name]["clean"].get("deep"))
    if quick:
        return
    check(len(logs)==256 and max(worst.values())<.001, "not a matched terminal study")
    mesh = load_json(root()/f"mesh_{role}.json")["cases"]
    for k,v in results["full"].items():
        check(v["hand5"]==bool(mesh[k]["hands5"]) and v["foot5"]==bool(mesh[k]["feet5"])
              and abs(v["hand"]-mesh[k]["hands_m"])<.00025 and abs(v["foot"]-mesh[k]["feet_m"])<.00025,
              "different deployed threshold or height")
    check(all(x["all"]["n"]==256 and x["clean"]["n"]==96 for x in report.values()), "denominator")
    record(root()/f"ablation_{role}.json", dict(logs=logs, parity=worst, exact=exact, records=results,
           effects=report, binding=binding, clean=clean, batch=batch, method=code("components")), verify)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=ROLES)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--batch", type=int, choices=(1,2,4,8), default=2)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    run(args.role, args.verify, args.quick, args.batch)
