"""Eight-group side transfer. Independent data loading for report validation."""
from collections import Counter
from pathlib import Path
from round1.codec import check,sha256
from round3.protocol import load_json,write
from round5.clean import digest
from round7.compare import pair_ci
from .compare import ROLES
from .crossed import get_data,sources
from .data import root


def read(trial,role,rows):
    entry,plan,fused=sources(trial,role)
    folder=root()/"crossed"/trial/role
    doc=load_json(folder/"results.json")
    check(doc["entry"]==sha256(entry) and doc["role"]==role and
          doc["model"]==sha256(plan) and doc["design"]==digest(rows)
          and doc["fused"]==fused, "wrong model")
    for r in rows:
        k=r["case_id"]
        check(doc["hashes"][k]==sha256(folder/"motions"/(k+".npz")),"wrong test sequence")
    return doc


def check_pairs():
    rows,_=get_data()
    folder=root()/"crossed"
    summary=load_json(folder/"centered/summary.json")
    check(summary["lock"]==sha256(folder/"design.json") and summary["design"]==digest(rows),
          "wrong design lock")
    results={}
    for role in ROLES[-2:]:
        prior,updated=[read(t,role,rows) for t in ("http","centered")]
        old,new=[d["scores"]["normalized"] for d in (prior,updated)]
        by={}
        for n in (0,90,180):
            group=[r for r in rows if not n or r["future_frames"]==n]
            changes=Counter()
            for r in group:
                k=r["case_id"]
                a,b=(int(row[k]["continuous_success"]) for row in (old,new))
                changes["old"]+=a
                changes["new"]+=b
                changes["added"]+=max(b-a,0)
                changes["lost"]+=max(a-b,0)
                changes["n"]+=1
            by[str(n)]={**changes,"delta":pair_ci(group,old,new,None)}
        check(by["0"]["new"]==summary["roles"][role]["stats"]["total"]["passed"],
              "inconsistent side estimate")
        print(role,by)
        results[role]=by
    write(folder/"paired.json",dict(variants=results,summary=sha256(folder/"centered/summary.json"),
          code=sha256(Path(__file__)),control={k:sha256(folder/"http"/k/"results.json") for k in ROLES[-2:]}))


def material():
    p=root()/"crossed"
    d=load_json(p/"centered/summary.json")
    paired=load_json(p/"paired.json")
    check(paired["summary"]==sha256(p/"centered/summary.json") and paired["code"]==sha256(Path(__file__))
          and d["lock"]==sha256(p/"design.json"),"wrong paired controls")
    for role in ROLES:
        check(d["roles"][role]["source"]==sha256(p/"centered"/role/"results.json"),"side source changed")
    for k,h in paired["control"].items():
        check(sha256(p/"http"/k/"results.json")==h,"old R8 response changed")
    return d,paired


if __name__=="__main__":
    check_pairs()
