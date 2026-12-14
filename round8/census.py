"""Reproduce the initial local non-mirrored text census (training permission checked separately)."""
import re
from round1.benchmark import token,actor
from round1.codec import check
from round3.protocol import DATA,write
from round5.clean import digest
from .data import root,lineage,CROPS,screen


def inventory():
    held,older,index=lineage()
    rows=[]
    count=0
    for key,r in index.items():
        if r["mirrored"].lower()!="false":
            continue
        count+=1
        lines=(DATA/r["text_path"]).read_text().splitlines()
        if not any(re.search(r"\bsalut|military greet|hand (?:up )?to (?:his |her |the |their )?(?:right )?temple",
                             line.split("#")[0],re.I) for line in lines):
            continue
        group=token(r["source_group"])
        ok=r["split"]=="train" and group not in held|older and actor(r) not in held
        rows.append(dict(id=key,group=group,actor=actor(r),eligible=ok,selected=key in CROPS))
    retained=[m for m,x in screen()]
    check({m["source_id"] for m in retained}=={v["id"] for v in rows if v["eligible"] and v["selected"]},
          "delta differs from census")
    report=dict(sources=count,matched=len(rows),eligible=sum(x["eligible"] for x in rows),
                independent=len({r["group"] for r in retained}),actors=len({r["actor"] for r in retained}),
                frames=sum(b-a for a,b in CROPS.values()),rows=rows,digest=digest(rows))
    check((count,len(rows),report["eligible"])==(13423,28,16),"unexpected data revision")
    write(root()/"census.json",report)
    print({k:v for k,v in report.items() if k!="rows"})


if __name__=="__main__":
    inventory()
