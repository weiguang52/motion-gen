"""Complementary fixed-tail replay. Counterfactuals never enter the closed-loop counts."""
import argparse
from collections import defaultdict
import numpy as np

from round1.codec import check, sha256, decode201
from round3.metrics import posture
from round3.protocol import write, load_json
from round5.clean import digest
from round11.onset import stats
from round12.audit import verified as baseline, motion
from round12.metrics import stable, held, evaluate
from round12.plan import load
from round12.histories import rigs
from .paths import ROLES, root, prior, record, code
from .client import runtime, capture, session
from .audit import identity_for, verify_flow
from .route import STAND, FLOOR, STAY, ASCEND


def design(role):
    parent = role.replace("r13_","r11_")
    src, archive = baseline(parent)
    inputs = {}
    rows = []
    for row in load()["rows"]:
        if row["phase"]!="up":
            continue
        cid = row["case_id"]
        # Replay old, including failed, histories. Every repeat is an independent call.
        inputs[cid] = motion(src,cid,archive["rows"][cid])["history"]
        rows.append(dict(row, turn=1, prefix=cid))
    check(len(rows)==len(inputs)==256, "unpaired history")
    return rows, inputs, archive["rows"], src


def replay(role):
    identity, src, entry = runtime(role)
    dest = root()/"repeat"/role
    rows, origins, _, historic = design(role)
    dest.mkdir(parents=True, exist_ok=False)
    with session(role,dest,src,entry) as conn:
        capture(conn,role,dest,rows,origins,identity)
    write(dest/"complete.json", dict(rows=digest(rows), source=sha256(historic/"responses.json"),
          responses=sha256(dest/"responses.json"), startup=sha256(dest/"startup.json")))


def assess(role, verify):
    dest = root()/"repeat"/role
    rows, origins, old, src = design(role)
    completed = load_json(dest/"complete.json")
    data = load_json(dest/"responses.json")
    identity = identity_for(role)
    rig, display = rigs()
    check(completed == dict(rows=digest(rows), source=sha256(src/"responses.json"),
          responses=sha256(dest/"responses.json"), startup=sha256(dest/"startup.json"))
          and identity==data["identity"] and set(data["rows"])==set(origins), "incomplete evidence")
    parent = identity["parent"]
    prior_scores = load_json(prior()/f"scores_{parent}.json")["rows"]
    groups, scores = defaultdict(list), {}
    for row in rows:
        cid = row["case_id"]
        m = data["rows"][cid]
        r = m["route"]
        z = motion(dest,cid,m)
        verify_flow(z, origins[cid], row, m, role, rig, display, identity, None)
        check(m["input"]==old[cid]["input"] and r["state"]==old[cid]["route"]["state"],
              "different input or support")
        x = np.concatenate((z["past"],z["native"]))
        a = evaluate(x,display,row)
        j = decode201(x,display)["joints"]
        low, high, _, _ = posture(j[20:])
        prev_low, prev_high, _, _ = posture(j[:20])
        state = r["state"]
        if state==STAND:
            check(r["direction"]==STAY and r["repeat"], "repeated ascent")
        if state==FLOOR:
            check(r["direction"]==ASCEND and not r["repeat"], "missed rise")
        label = ("unknown","stand","floor")[state]
        arm = prior_scores[cid]["native"]["shoulder"]
        item = dict(route=r, before=arm, after=a["shoulder"], seam=a["seam"],
                    high=stable(prev_high), low=stable(prev_low), held=held(high,low),
                    end=stable(high), task=a["task"],
                    drop_cm=float((j[19,0,1]-j[20:,0,1].min())*100.))
        scores[cid] = item
        groups[label].append(item)
    report = {}
    for name,g in groups.items():
        counts = {k:sum(int(z[k]) for z in g) for k in ("high","low","held","end","task","seam")}
        report[name] = dict(n=len(g), **counts,
           fall=np.percentile([v["drop_cm"] for v in g], [50,95,100]).tolist(),
           **{k:stats([r[k] for r in g]) for k in ("before","after")})
        print(role, name, len(g), counts, report[name]["before"]["peak_events"],
              report[name]["after"]["peak_events"])
    record(root()/f"repeat_{role}.json", dict(method=code("repeat"), groups=report,
            scores=scores, source=sha256(dest/"complete.json")),verify)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ROLES)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--verify", action="store_true")
    opt = p.parse_args()
    check(not (opt.replay and opt.verify), "choose replay or verification")
    if opt.replay:
        replay(opt.role)
    assess(opt.role,opt.verify)
