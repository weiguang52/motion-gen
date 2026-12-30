"""Shared development decision for both seeds. No held outcomes are consulted."""
from collections import Counter
from pathlib import Path
from round1.codec import sha256,check
from round3.protocol import load_json,write
from round5.clean import digest
from round7.learn import SEEDS
from round8.pilot import roster as pilot_rows
from .pilot import scores
from .bridge import roster
from .data import root,parent
from .binding import recipe
from .resolve import weights
from .shape import identity

STAGES=("s800","guard","mid")


def objective(report,reference):
    a=report["study"]
    b=report["display"]
    h=a["shake"]+a["nod"]
    c=report["cadence"]
    hits=sum(v["any_hit"] for v in report["contact"].values())
    eligible=(a["seams"]==528 and a["passed"]>=reference["passed"] and a["short"]>reference["short"]
              and a["side"]>=reference["side"] and a["repeat"]>=reference["repeat"]
              and h>=reference["nod"]+reference["shake"]-2 and hits<=8)
    # Preference in equivalent counts, shared across both runs. This is only
    # a development tie-break. Held pass/fail uses the unchanged R8 measures.
    rhythm=abs(c["intervals_s"][1]-.417)
    opening=max(0.,10.-c["excursion_cm"][1],c["excursion_cm"][1]-15.)
    value=(a["passed"]+a["side"]+2*a["short"]+a["repeat"]+h+
           b["salute"]-2*hits-12.*rhythm-2.*opening)
    return dict(eligible=eligible,value=round(value,4))


def decide():
    rows,_=pilot_rows()
    d=digest(rows)
    ref=Counter()
    for seed in SEEDS:
        src=load_json(parent()/"prior_dev"/f"episode_{seed}"/"scores.json")
        check(src["digest"]==d,"unpaired development")
        ref.update(scores(src))
    check((ref["seams"],ref["passed"],ref["short"],ref["side"],ref["repeat"])==
          (528,486,23,181,38),"development reference changed")
    reports={}
    for stage in STAGES:
        path=root()/f"full_{stage}.json"
        result=load_json(path)
        check(result["source"]==identity(),"different terminal layer")
        totals=Counter()
        parts={}
        models={}
        for seed in SEEDS:
            src=root()/"joint"/f"{stage}_{seed}"/"scores.json"
            record=load_json(src)
            _,m=weights(seed,"cpu",stage)
            check(record["digest"]==d and record["meta"]["shape"]==identity() and
                  record["meta"]["adapter"]==m["sha256"] and record["probe"]==sha256(
                    Path(__file__).with_name("pilot.py")),"unverified candidate")
            check(len(record["cases"])==264 and all(record["cases"][r["case_id"]]["row"]==r
                  for r in rows),"incomplete development arm")
            v=scores(record)
            totals.update(v)
            parts[str(seed)]=dict(scores=dict(v),source=sha256(src))
            models[str(seed)]=m["sha256"]
        check(dict(totals)==result["study"] and all(v["n"]==48 and v["tested"]==5520
                      for v in result["contact"].values()),"incomplete geometry evaluation")
        stats={k:v for k,v in result.items() if k!="details"}
        reports[stage]=dict(**stats,arms=parts,models=models,file=sha256(path),**objective(result,ref))
        print(stage,dict(totals),objective(result,ref),flush=True)
    valid=[k for k in STAGES if reports[k]["eligible"]]
    check(bool(valid),"no candidate met the development requirements")
    best=max(valid,key=lambda k:reports[k]["value"])
    return dict(stage=best,approved_for_replay=True,models=reports[best]["models"],
                reference=dict(ref),candidates=reports,dev=d,code=recipe(),
                evidence=sha256(parent()/"calibration.npz"),
                roster={k:digest(v) for k,v in roster().items()})


if __name__=="__main__":
    obj=decide()
    dest=root()/"selection.json"
    if dest.exists():
        check(obj==load_json(dest),"selection mismatch")
    else:
        write(dest,obj)
    print("LOCKED",obj["stage"],obj["models"],sha256(dest))
