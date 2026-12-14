"""Post-hoc display-rig shoulder speeds. Diagnostic only, never imported by a sampler."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from round1.codec import check, decode201, read_npz, sha256
from round3.metrics import geodesic
from round3.protocol import load_json, write
from .data import root
from .measures import ROLES, archive, source
from .surface import folder
from .bridge import roster


def peak(angles, joints):
    """Return the landing frame (zero-based within the future) of the largest shoulder step."""
    check(angles.shape==(len(joints),22,3,3) and joints.shape==(len(joints),22,3)
          and len(joints)>1, "bad display sequence")
    q=angles[:,16:18].astype(float)
    speeds=geodesic(q[1:],q[:-1])*30.
    check(np.isfinite(speeds).all() and np.isfinite(joints).all(), "invalid display motion")
    t,s=np.unravel_index(np.argmax(speeds),speeds.shape)
    v=float(speeds[t,s])
    distance=np.linalg.norm(joints[t+1,20+s]-joints[t,20+s])*100.
    return dict(frame=int(t+1), joint=int(16+s), peak=round(v,3), high=bool(v>1000.),
                wrist_cm=round(float(distance),3))


def summarize(data):
    n=len(data)
    check(n==128,"missing unilateral records")
    high=[r for r in data if r["high"]]
    v=[r["peak"] for r in data]
    return dict(n=n,high=len(high),early=sum(r["frame"]<15 for r in high),
                peak=np.round(np.percentile(v,[50,95,100]),2).tolist(),
                max_step=max(r["wrist_cm"] for r in data))


def run(verify=False):
    p=root()/"onset.json"
    check(p.exists()==verify,"expected a new audit or --verify")
    rows=roster()["crossed"]
    results={}
    for role in ROLES:
        doc=archive(role,"crossed")
        values={}
        for row in rows:
            key=row["case_id"]
            path=folder(role,"crossed")/"motions"/(key+".npz")
            check(sha256(path)==doc["sha256"][key],"different archived sample")
            z=read_npz(path)
            state=decode201(z["native"],z["rest"])
            item=peak(state["pose_mats"],state["joints"])
            check(item["peak"]<=doc["scores"]["native"][key]["angular_peak"]+.01,
                  "inconsistent speed")
            values[key]=dict(action=row["action"],**item)
        stats={a:summarize([r for r in values.values() if r["action"].startswith(a+"_")])
               for a in ("wave","point")}
        results[role]=dict(stats=stats,items=values,archive=sha256(source(role,"crossed")))
        print("SHOULDER",role,stats,flush=True)
    result=dict(code=sha256(Path(__file__)),roles=results)
    if verify:
        check(result==load_json(p),"post-hoc speed audit changed")
    else:
        write(p,result)


def records():
    result=load_json(root()/"onset.json")
    check(result["code"]==sha256(Path(__file__)) and
          all(result["roles"][role]["archive"]==sha256(source(role,"crossed")) for role in ROLES),
          "stale onset evidence")
    return result["roles"]


def markers(row, data):
    if row["tag"]!="crossed":
        return []
    check(len(row["ids"])==1 and row["joins"]==[20],"unexpected onset clip")
    actual=[]
    for role in ROLES[-2:]:
        item=data[role]["items"][row["ids"][0]]
        check(row["actions"]==[item["action"]] and 20+item["frame"]<row["frames"],
              "onset clip misaligned")
        actual.append(item)
    return actual


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--verify",action="store_true")
    run(a.parse_args().verify)
