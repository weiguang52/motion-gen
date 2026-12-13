"""R8 paired controls. Validate the archived R6/R7 protocols and score the actual returned NPYs."""
import argparse
from pathlib import Path
from round1.codec import check,sha256
from round3.protocol import load_json,write
from round4.baselines import datasets,PROTOCOL
from round5.clean import digest
from round6.config import SEEDS
from round7 import compare as history
from round7.compare import see,multi,pair_ci,fps_stats
from round7.exposure import describe
from .surface import groups,folder
from .data import root,parent
from .sample import recipe
from .field import weights

ROLES=history.ROLES+tuple("r8_"+str(s) for s in SEEDS)
FROZEN="1779b1a978c0c191038ad6e26020d662a89c5f3568babcd9b0141d34c35f4359"


def locked_output(role,trial):
    if role in history.ROLES:
        return history.locked_output(role,"http")
    seed=role.split("_")[1]
    check(trial in ("http","centered"),"unknown recipe")
    p=root()/seed/("raw" if trial=="http" else trial)
    raw=load_json(p/"offline.json")
    d=root()/trial/role
    link=load_json(d/"identity.json")
    if trial=="centered":
        from .center import identity
        paired=load_json(root()/"paired_dev.json")
        check(paired["code"]==identity()==link["innovation"] and paired["pass_gate"]
              and not link["short"],"unpaired prior")
    code=recipe()
    code.update({n:sha256(Path(__file__).with_name(n+".py"))
                 for n in ("worker","graph","loopback","entry")})
    check(link["code"]==code and link["role"]==role and
          link["adapter"]==weights(int(seed),"cpu")[1]["sha256"] and
          link["evidence"]==sha256(root()/"calibration.npz"),"wrong HTTP weights")
    check(raw["raw"]==sha256(p/"raw.json"),"raw score changed")
    for tag in ("primary","swap"):
        f=p/tag/"complete.json"
        check(raw[tag]["archive"]==sha256(f) and load_json(f)["source"]==recipe() and
              load_json(f).get("innovation")==link.get("innovation") and
              load_json(f)["adapter"]==link["adapter"],"wrong raw recipe")
    timing=load_json(d/"summary.json")
    check(timing["variant"]==role and timing["timing"]==sha256(d/"timing.jsonl") and
          timing["startup"]==sha256(d/"startup.json") and digest(load_json(d/"plan.json"))==timing["plan"]
          and load_json(d/"startup.json")["profile_launches"]==16,"incomplete timing")
    return raw,timing


def verify_inputs(role,tag,trial,rows,past):
    if role in history.ROLES:
        return history.verify_inputs(role,tag,"http",rows,past)
    path=folder(role,tag,trial)/"serialized.json"
    data=load_json(path)
    base=root()/trial/role/"surface"
    surf=load_json(base/(tag+".json"))
    check(data["protocol"]==PROTOCOL and surf["source"]==sha256(path) and
          surf["sha256"]==sha256(base/(tag+".npz")) and data["variant"]==role
          and data["eval_set"]==digest(rows) and surf["hand_error_m"]<2.e-5,"mesh linkage")
    ids={r["case_id"] for r in rows}
    check(len(rows)==len(ids) and ids==set(data["scores"]["normalized"])==set(surf["cases"])
         ==set(data["scores"]["native"]),"case identity")
    return data,surf


def run(trial):
    archive=parent()/"http/comparison.json"
    check(sha256(archive)==FROZEN,"controls changed")
    frozen=load_json(archive)["variants"]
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
                        mesh_check_um=1e6*max(surf["global_error_m"],surf["foot_error_m"],surf.get("hand_error_m",0.)),
                        sha256=surf["source"], clips=surf["sha256"])
            if role in history.ROLES:
                check(table["sha256"]==frozen[role]["groups"][tag]["sha256"] and
                    table["clips"]==frozen[role]["groups"][tag]["clips"],"unpaired baseline")
            if tag=="novel":
                table["without_salute"]=see([r for r in rows if r["action"]!="salute"],scores)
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
        a,b = "r7_"+str(seed),"r8_"+str(seed)
        ci[str(seed)] = {tag:pair_ci(rows,snapshots[a,tag],snapshots[b,tag],
                                     "express" if tag!="novel" else None)
                         for tag,rows in roster.items() if tag!="turns"}
    write(root()/trial/"comparison.json",dict(variants=result,protocol=PROTOCOL,ci=ci,control=FROZEN))
    print("REPORT",ci)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trial",default="http")
    run(p.parse_args().trial)
