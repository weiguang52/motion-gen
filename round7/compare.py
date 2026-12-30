"""Reconcile raw and post-HTTP evidence. No averaging of checkpoints or cherry-picked seeds."""
from collections import Counter, defaultdict
import argparse

import numpy as np

from round1.codec import check, sha256, read_npz
from round3.protocol import load_json, write
from round4.baselines import datasets, PROTOCOL
from round5.clean import digest
from round5.rig import rebase
from round6.config import output, SEEDS
from .data import root
from .metrics import evaluate
from .exposure import describe
from .surface import groups, folder

ROLES = tuple("r"+str(g)+"_"+str(s) for g in (6,7) for s in SEEDS)


def locked_output(role, trial):
    """Original R6 and fresh R7 controls. Only primary R6 reuses previous HTTP captures."""
    seed = role.split("_")[1]
    prior = role.startswith("r6_")
    p = output()/seed/"palm" if prior else root()/seed/"raw"
    raw = load_json(p/"offline.json")
    check(raw["raw"]==sha256(p/"raw.json"), "raw score changed")
    d = root()/trial/role
    timing = load_json(d/"summary.json")
    check(timing["variant"]==role and timing["timing"]==sha256(d/"timing.jsonl") and
          timing["startup"]==sha256(d/"startup.json") and digest(load_json(d/"plan.json"))==timing["plan"]
          and load_json(d/"startup.json")["profile_launches"]==16,"incomplete timing")
    return raw,timing


def verify_inputs(role,tag,trial,rows,past):
    parent = folder(role,tag,trial)
    path = parent/"serialized.json"
    data = load_json(path)
    base = root()/trial/role/"surface"
    surf = load_json(base/(tag+".json"))
    check(data["protocol"]==PROTOCOL and surf["source"]==sha256(path) and
          surf["sha256"]==sha256(base/(tag+".npz")) and data["variant"]==role,
          "mesh linkage")
    raw = data["scores"]["normalized"]
    case_ids = {r["case_id"] for r in rows}
    check(len(rows)==len(case_ids) and case_ids==set(raw)==set(surf["cases"]), "case identity")
    if role.startswith("r6_") and tag=="primary":
        for r in rows:
            key = r["case_id"]
            f = parent/"motions"/(key+".npz")
            z = read_npz(f)
            check(sha256(f)==data["sha256"][key],"damaged control")
            h = past[r["prefix_id"]]
            x,_ = rebase(z["native"],z["rest"],h["rest_joints"])
            v = evaluate(np.concatenate([h["hy"],x]),r,h["rest_joints"],tag)
            check(v["continuous_success"]==raw[key]["continuous_success"],"legacy score mismatch")
            raw[key]=v
    return data,surf


def see(rows,scores):
    stack = [scores[r["case_id"]] for r in rows]
    n = len(stack)
    def quant(key):
        vals = [r[key] for r in stack if r.get(key) is not None]
        return np.percentile(vals,[50,95,100]).tolist() if vals else None
    return dict(n=n,passed=sum(int(r["continuous_success"]) for r in stack),
                speed=quant("angular_peak"),fast=sum(r["angular_peak"]>740 for r in stack),
                seam=sum(r["seam_ok"] for r in stack),peak_join=quant("seam_deg_s"),
                join_m=quant("seam_joint_m"),root_join_m=quant("seam_root_m"),
                jump=quant("jump_m_s"),wrist=sum(r["wrist_min_m"]<-.05 for r in stack),
                time_up=quant("standing_s"),drift=quant("xz_end_m"),yaw=quant("yaw_max_deg"),
                retained=sum(r.get("stand",r["floor"]) for r in stack),
                warnings=sum(r["warning"] for r in stack))


def multi(rows,scores,mesh):
    out = {}
    seq = defaultdict(list)
    for r in rows:
        seq[r["chain"]].append(r)
    check(len(seq)==48,"incomplete chains")
    totals = Counter()
    for k in range(3):
        stacks = [s for a,s in seq.items() if int(a.split("-")[1])==k]
        check(len(stacks)==16, "insufficient runs")
        passed, failures = [],[]
        for series in stacks:
            path = [r["case_id"] for r in series]
            for a,b in zip(path,path[1:]):
                check(mesh[b]["previous"]==a and mesh[a]["tail_hash"]==mesh[b]["input_hash"],
                      "not closed loop")
            (passed if all(scores[i]["continuous_success"] for i in path) else failures).append(series[0]["chain"])
        out[str(k)] = dict(ok=len(passed),n=len(stacks),failed=failures,
           turns=[dict(action=g[0]["action"],**see(g,scores)) for g in zip(*stacks)])
        totals["ok"]+=len(passed)
    out["ok"]=totals["ok"]
    out["joins"]={str(i):see([r for r in rows if r["turn"]==i],scores) for i in (1,2,3)}
    return out


def pair_ci(rows,old,new,kind="express"):
    # One draw selects a whole original motion group, including its related prefixes and seeds.
    blocks = defaultdict(list)
    for r in rows:
        if kind and r["condition"]!=kind:
            continue
        cid = r["case_id"]
        blocks[r.get("group",r["prefix_id"])].append(int(new[cid]["continuous_success"])-
                                                       int(old[cid]["continuous_success"]))
    check(len(blocks)==8,"uncertainty requires the 8 independent sources")
    stats = np.asarray([[sum(v),len(v)] for v in blocks.values()],float)
    rng = np.random.default_rng(77413)
    a = stats[rng.integers(0,len(blocks),size=(5000,len(blocks)))].sum(1)
    return dict(pp=100*stats[:,0].sum()/stats[:,1].sum(),
                ci=np.percentile(100*a[:,0]/a[:,1],[2.5,97.5]).tolist(), clusters=len(blocks))


def fps_stats(timing):
    return {k:v["latency_ms"] for k,v in timing["stats"].items()}

def run(trial):
    roster = groups()
    _,past=datasets()
    result,snapshots,ci = {},{},{}
    for role in ROLES:
        raw,timing = locked_output(role,trial)
        summary = dict(raw={tag:raw[tag] for tag in ("primary","swap")},timing=fps_stats(timing),
                       plan=timing["plan"], groups={})
        for tag,rows in roster.items():
            data,surf=verify_inputs(role,tag,trial,rows,past)
            scores = data["scores"]["normalized"]
            snapshots[role,tag] = scores
            table = dict(overall=see(rows,scores),surface=surf["stats"], fk_max_mm=data["fk_max_mm"],
                        mesh_check_um=1e6*max(surf["global_error_m"],surf["foot_error_m"]),
                        sha256=surf["source"], clips=surf["sha256"])
            if tag in ("primary","swap"):
                for kind in ("express","rise","hold"):
                    cohort = [r for r in rows if r["condition"]==kind]
                    table[kind] = see(cohort,scores)
                    table[kind]["native_pass"] = sum(data["scores"]["native"][r["case_id"]]["continuous_success"]
                                                        for r in cohort)
                    table[kind]["native_wrist"] = sum(data["scores"]["native"][r["case_id"]]["wrist_min_m"]<-.05
                                                         for r in cohort)
                table["side"] = see([r for r in rows if r["condition"]=="express"
                                    and r["action"].endswith(("_l","_r"))],scores)["passed"]
                table["clap"] = describe([v["clap"] for v in scores.values() if "clap" in v])
            if tag=="turns":
                table["multi"] = multi(rows,scores,data["mesh"])
            else:
                cases = [r for r in rows if r.get("condition","express")=="express"]
                table["actions"] = {k:see([r for r in cases if r["action"]==k],scores)["passed"]
                                    for k in sorted({r["action"] for r in cases})}
            summary["groups"][tag]=table
        check(raw["primary"]["bitwise"]==160,"no-prefix regression")
        result[role]=summary
        print(role,summary["groups"]["primary"]["express"]["passed"],
              summary["groups"]["primary"]["clap"],summary["groups"]["novel"]["actions"],
              summary["groups"]["turns"]["multi"]["ok"])
    check(len({v["plan"] for v in result.values()})==1,"different timing plans")
    for seed in SEEDS:
        a,b = "r6_"+str(seed),"r7_"+str(seed)
        ci[str(seed)] = {tag:pair_ci(rows,snapshots[a,tag],snapshots[b,tag],
                                     "express" if tag!="novel" else None)
                         for tag,rows in roster.items() if tag!="turns"}
    write(root()/trial/"comparison.json",dict(variants=result,protocol=PROTOCOL,ci=ci))
    print("REPORT",ci)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trial",default="http")
    run(p.parse_args().trial)
