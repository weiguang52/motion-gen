"""Support and upper-motion diagnostics, independent of training and routing decisions."""
import argparse
from collections import defaultdict
import numpy as np

from round1.codec import check, sha256, decode201
from round3.protocol import load_json
from round3.metrics import geodesic
from round12.audit import motion
from round12.plan import load
from .paths import prior, root, ROLES, code, record


def q(x):
    a = np.asarray(x)
    check(len(a)>0 and np.isfinite(a).all(), "bad motion sample")
    return np.percentile(a,[50,95,99,100],axis=0).round(4).tolist()


def displacement(j):
    x = j[:,7:9][:,:,[0,2]]
    return float(np.linalg.norm(x[1:]-x[:1],axis=-1).max()*100.)


def measure(z):
    x = np.concatenate((z["past"][-1:],z["native"]))
    d = decode201(x,z["rest"])
    j, pose = d["joints"].astype(float), d["pose_mats"].astype(float)
    arm = j[:,20:22]-j[:,9:10]
    amp = float(np.linalg.norm(arm[1:]-arm[:1],axis=-1).max()*100.)
    rate = geodesic(pose[1:,:12],pose[:-1,:12])*30.
    wrist = np.linalg.norm(np.diff(arm,axis=0),axis=-1)
    return dict(ankle_cm=displacement(j), excursion_cm=amp,
                wrist_cm_s=float(np.mean(wrist)*3000.), lower_dps=float(rate.max()),
                step_cm=float(np.max(abs(np.diff(j[:,0,1])))*100.)), j


def run(verify=False):
    rows = load()["rows"]
    results = {}
    for role in ROLES:
        for version in (role.replace("r13","r11"),role):
            src = (root() if version==role else prior())/"http"/version
            entries = load_json(src/"responses.json")["rows"]
            check(sha256(src/"responses.json")==load_json(src/"complete.json")["responses"], "stale motion")
            scores, groups, worst = {}, defaultdict(list), []
            first = []
            for r in rows:
                cid = r["case_id"]
                scores[cid], j = measure(motion(src,cid,entries[cid]))
                if r["phase"]=="multi":
                    if r["turn"]==1:
                        first = [j[:1]]
                    first.append(j[1:])
                    if r["turn"]==3:
                        worst.append(displacement(np.concatenate(first)))
                groups[r["phase"]].append(scores[cid])
            check(len(worst)==128,"missing trajectories")
            data = {k:{name:q([t[name] for t in v]) for name in v[0]} for k,v in groups.items()}
            results[version] = dict(rows=scores, groups=data, chain_ankle_cm=q(worst),
                                    source=sha256(src/"complete.json"))
            print(version, "three-turn ankles", q(worst), "excursion", data["single"]["excursion_cm"])
    record(root()/"stability.json", dict(roles=results,method=code("stability")), verify)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    run(p.parse_args().verify)
