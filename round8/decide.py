"""Development-only summary. Both arms must use the same training stage."""
from collections import Counter
from pathlib import Path
from round1.codec import check,sha256
from round3.protocol import load_json,write
from round7.learn import SEEDS
from .data import root
from .pilot import roster
from round5.clean import digest


def summarize(stage,seed,tag="choose"):
    here=root()
    p=here/tag/f"{stage}_{seed}"/"scores.json"
    data=load_json(p)
    model=load_json(here/stage/str(seed)/"verified.json")
    probe=load_json(here/stage/f"probe_{seed}.json")
    rows,past=roster()
    check(len(data["cases"])==len(rows)==264 and data["digest"]==digest(rows)
          and model["sha256"]==probe["model"]==data["meta"]["adapter"],"unpaired pilot")
    by=Counter()
    for r in rows:
        o=data["cases"][r["case_id"]]
        check(o["row"]==r,"changed task")
        value=int(o["proxy"]["continuous_success"])
        by["passed"]+=value
        by[r["action"]]+=value
        by["seams"]+=int(o["proxy"]["seam_ok"])
        if r["action"].endswith(("_l","_r")):
            by["side"]+=value
        if r["future_frames"]==75 and r["action"].startswith("wave_"):
            by["short"]+=value
    by["repeat"]=data["claps"]["repeat"]
    a=probe["results"]
    print(stage,seed,dict(by),"opening",data["claps"]["excursion_cm"][1])
    return dict(cases=dict(by),model=model["sha256"],probe=a,claps=data["claps"],
                source=data["meta"]["source"],identity=sha256(p))


def compare():
    candidates={stage:[summarize(stage,s) for s in SEEDS] for stage in ("episode","sustain")}
    src=[u["source"] for trial in candidates.values() for u in trial]
    check(all(d==src[0] for d in src),"different pilot recipes")
    for stage,pair in candidates.items():
        total=Counter()
        for d in pair:
            total.update(d["cases"])
        print(stage,{k:total[k] for k in ("passed","side","seams","short","wave_r","shake","nod","repeat")})
    write(root()/"pilot_summary.json",dict(rows=candidates,code=sha256(Path(__file__))))


if __name__=="__main__":
    compare()
