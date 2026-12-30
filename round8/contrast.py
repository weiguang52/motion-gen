"""Same-seed contrasts. Keep the initial R8 selection separate from the extra sampler."""
from collections import Counter
from pathlib import Path
import numpy as np

from round1.codec import check, read_npz, sha256, decode201
from round3.protocol import load_json,write,bins
from round4.baselines import datasets
from .diagnostics import subset_delta
from .center import identity
from .compare import ROLES,verify_inputs
from .data import root
from .surface import groups


def raw_pairs(seed, sets):
    counts=Counter()
    for tag in ("primary","swap"):
        paths=[root()/seed/k/tag for k in ("raw","centered")]
        meta=[load_json(p/"complete.json") for p in paths]
        for i,(h,n,rows) in enumerate(bins(sets[tag],10)):
            fname=f"pack_{i:03}.npz"
            pair=[]
            for p,c in zip(paths,meta):
                check(c["files"][fname]==sha256(p/fname),"wrong raw file")
                q=read_npz(p/fname)
                check(q["ids"].tolist()==[r["case_id"] for r in rows], "IDs")
                pair.append(q["result"])
            for j,r in enumerate(rows):
                same=np.array_equal(pair[0][j],pair[1][j])
                key=("stock" if not h else r["condition"] if r["condition"]!="express"
                    else "long" if n==180 else "short")
                if key!="short":
                    check(same, "control changed: "+r["case_id"])
                counts[key]+=1
                counts[key+"_equal"]+=int(same)
    check(counts["stock"]==160 and counts["hold"]==counts["rise"]==400
          and counts["long"]==counts["short"]==200,"paired sample counts")
    return dict(counts)


def flip(rows,old,new):
    x=[(old[r["case_id"]]["continuous_success"],new[r["case_id"]]["continuous_success"]) for r in rows]
    return dict(n=len(x),improved=sum(b and not a for a,b in x),
                lost=sum(a and not b for a,b in x),delta=subset_delta(rows,old,new))


def run():
    sets,past=datasets()
    all_rows=groups()
    checks={}
    fusion=[]
    for role in ROLES[-2:]:
        folder=root()/"centered"/role
        spec=load_json(folder/"identity.json")
        check(spec["innovation"]==identity(),"sampler changed")
        fusion.append(spec["fused"])
        seed=role.split("_")[1]
        checks[seed]=dict(bitwise=raw_pairs(seed,sets))
        for tag,rows in all_rows.items():
            data=[verify_inputs(role,tag,variant,rows,past)[0]
                  for variant in ("http","centered")]
            result={}
            if tag in ("primary","swap"):
                for key,cohort in (("express",[r for r in rows if r["condition"]=="express"]),
                                   ("side",[r for r in rows if r["action"].endswith(("_l","_r"))])):
                    result[key]=flip(cohort,*(d["scores"]["normalized"] for d in data))
                # Compiled arithmetic can round differently. Check exported
                # geometry even when RAW controls are elementwise identical.
                errors=[]
                for r in rows:
                    if r["condition"]=="express" and r["future_frames"]!=180:
                        continue
                    k=r["case_id"]
                    pair=[]
                    for trial,d in zip(("http","centered"),data):
                        p=root()/trial/role/tag/"motions"/(k+".npz")
                        check(sha256(p)==d["sha256"][k],"wrong HTTP pair")
                        q=read_npz(p)
                        pair.append(decode201(q["native"],q["rest"])["joints"])
                    errors.append(float(np.linalg.norm(pair[1]-pair[0],axis=-1).max()*1000))
                result["unchanged_controls"]=len(errors)
                result["joint_peak_mm"]=np.percentile(errors,[50,95,100]).tolist()
            if tag=="novel":
                for name in ("normalized","native"):
                    result[name]=flip([r for r in rows if r["action"]!="salute"],
                                        *(d["scores"][name] for d in data))
            checks[seed][tag]=result
        print(role,checks[seed])
    check(len(set(fusion))==1, "inconsistent optimization")
    roots=[root()/k/"comparison.json" for k in ("http","centered")]
    write(root()/"centered/contrast.json",dict(results=checks,fused=fusion[0],
          inputs=[sha256(p) for p in roots],source=sha256(Path(__file__))))


if __name__=="__main__":
    run()
