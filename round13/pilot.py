"""Development-only real tails, different sampling seeds, never included in acceptance."""
import argparse
from collections import Counter

import numpy as np

from round1.benchmark import actor, mapping, token
from round1.codec import check, sha256, decode201
from round3.protocol import DATA, write, load_json
from round4.baselines import datasets
from round9.bridge import fingerprint
from round12.histories import candidate, rigs
from round12.plan import prompt, SIT, RISE, SERIES
from round12.metrics import evaluate
from round12.audit import motion
from .paths import root, ROLES
from .client import runtime, session, capture
from .attitude import measure


def histories():
    study, display = rigs()
    rows = [r for r in mapping(DATA) if r["split"]=="train" and r["mirrored"].lower()=="false"
            and int(r["frames"])>=90 and float(r["fps"])==30.]
    seen, result = set(), {}
    for r in sorted(rows, key=lambda v: token("posture-dev:"+v["id"])):
        person = actor(r)
        if person in seen:
            continue
        a = np.load(DATA/"new_joint_vecs"/(r["id"]+".npy"), allow_pickle=False, mmap_mode="r")[-20:]
        match = candidate(a, study, display)
        if match is not None:
            seen.add(person)
            result["D%02d"%(len(result)+1)] = match[0]
            if len(result)==12:
                break
    check(len(result)==12, "development split")
    return result


def design():
    origins = histories()
    rows = []
    def add(k, pid, phase, key, text, n, seed, turn):
        rows.append(dict(case_id=k+"-"+str(turn), chain=k, turn=turn, prefix=pid,
                         phase=phase, action=key, text=text, n=n, seed=seed))
    for i, pid in enumerate(origins):
        for s, key in enumerate(SERIES[i % 8]):
            add("multi"+pid, pid, "multi", key, prompt(key), (90,180)[(i+s)%2], 913000+i*100+s, s+1)
        add("again"+pid, pid, "repeat", "rise", RISE, 90, 9131000+i, 1)
        for f, t in enumerate(SIT):
            name = "chain"+pid+"_"+str(f)
            n = (90, 180)[(i+f)%2]
            key = SERIES[i % 8][1]
            add(name, pid, "down", "sit", t, n, 914000+i, 1)
            add(name, pid, "seated", key, prompt(key), 270-n, 915000+i, 2)
            add(name, pid, "up", "rise", RISE, n, 916000+i, 3)
    _, past = datasets()
    for i, (pid, item) in enumerate(sorted(past.items())):
        if pid.startswith("P") and i % 2 == 0:
            origins[pid] = item["hy"]
            add("floor"+pid, pid, "up", "rise", RISE, (90, 180)[(i//2)%2], 917000+i, 1)
    return rows, origins


def inspect(out):
    from round13.body import Body
    from round6.plane import rot
    import torch
    body = Body()
    records = load_json(out/"responses.json")["rows"]
    data = {}
    for row in load_json(out/"roster.json")["rows"]:
        k = row["case_id"]
        v = records[k]
        z = motion(out, k, v)
        phase = row["phase"]
        x = np.concatenate([z["past"], z["native"]])
        rig = z["rest"]
        label = row if phase!="repeat" else dict(row, phase="single", action="comb")
        s = evaluate(x, rig, label)
        vtx = torch.as_tensor(z["native"])[None]
        low = body.low(body.world(rot(vtx))).numpy()[0]+x[20:, 1:2]+rig[0, 1]
        a = measure(x[20:], rig)
        data[k] = dict(phase="floor" if k.startswith("floor") else phase,
            route=v["route"], task=s["task"], entry=s["entry"], end=s["posture"],
            structure=s["structure"], seam=s["seam"], joint=s["seam_max_m"], step=s["seam_deg_s"],
            root=s["seam_root_m"], peak=s["shoulder"]["peak"], yaw=s["yaw"], frame=s["shoulder"]["frame"],
            foot=float(low[:, :2].min()), hand=float(low[:, 4:].min()), body=float(low.min()),
            support=float(np.median(low[-12:,2])), foot_gap=float(np.median(low[-12:,:2].min(1))),
            lean=np.median(a,axis=0).tolist())
    for phase in sorted({v["phase"] for v in data.values()}):
        a = [r for r in data.values() if r["phase"]==phase]
        yes = lambda field: sum(bool(q[field]) for q in a)
        print("RESULT", phase, len(a), Counter(u["route"]["direction"] for u in a), "structure", yes("structure"),
              "entry", yes("entry"), "end", yes("end"), "task", Counter(u["task"] for u in a))
        print("PHYSICAL", phase, "seams",yes("seam"), "peak", round(max(u["peak"] for u in a)),
              "foot/hand", [(sum(u[k]<-.05 for u in a), round(min(u[k] for u in a)*100,2)) for k in ("foot","hand")],
              "yaw",sum(u["yaw"]>90 for u in a), flush=True)
    return data


def run(role, name):
    check(name.isidentifier(), "nonlocal output")
    identity, src, entry = runtime(role)
    out = root()/"pilot"/name/role
    rows, origins = design()
    out.mkdir(parents=True, exist_ok=False)
    write(out/"roster.json", dict(rows=rows, sources={k: fingerprint(x) for k,x in origins.items()}))
    print("PILOT", name, role, len(rows), flush=True)
    with session(role, out, src, entry) as conn:
        capture(conn, role, out, rows, origins, identity, 24)
    write(out/"results.json", dict(scores=inspect(out), received=sha256(out/"responses.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("role", choices=ROLES)
    args = p.parse_args()
    run(args.role, args.name)
