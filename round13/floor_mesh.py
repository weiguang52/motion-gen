"""Compare the archived R11 floor exports against R13 using a single vertex mask."""
import argparse

import numpy as np
import torch

from round1.codec import check, sha256, read_npz
from round3.protocol import load_json
from round5.clean import digest
from round12.surface import bootstrap, per_frame, summary
from .floor import archive, prior_rows
from .paths import root, code, ROLES, record


def incidents(data):
    def mark(t, i):
        return bool(t[i+"5"])
    ids = [k for k,v in data.items() if mark(v,"hands") or mark(v,"feet")]
    result = dict(n=len(data), deep=len(ids))
    for region in ("hands","feet"):
        bad = [t for t in data.values() if mark(t,region)]
        result[region] = dict(deep=len(bad), inherited=sum(t[region+"_past"] for t in bad),
            late=sum(t[region+"_late"]>0 for t in bad),
            at_zero=sum(t[region+"_at"]==0 for t in bad),
            worst_cm=round(100.*min(t[region+"_m"] for t in data.values()), 4))
    return result, set(ids)


def compare(before, after):
    check(set(before)==set(after) and before, "not paired")
    old, a = incidents(before)
    new, b = incidents(after)
    return dict(before=old, after=new, shared=sorted(a&b), cleared=sorted(a-b), added=sorted(b-a))



@torch.inference_mode()
def run(role, verify):
    baseline = role.replace("r13_", "r11_")
    rows = prior_rows()
    items = archive(baseline, rows)
    target = root()/("floor_mesh_"+role+".json")
    new = load_json(target)
    check(new["methods"]==code("surface","body") and new["role"]==role and
          new["sha"]==sha256(target.with_suffix(".npz")), "different surface check")
    model, selected, *parts = bootstrap()
    check(new["vertices"]==[24256]+[len(v) for v in selected], "vertex masks")
    result = {}
    error = 0.
    for i in range(0,len(rows),12):
        xs = []
        group = rows[i:i+12]
        for r in group:
            name, checksum, _, _ = items[r["case_id"]]
            check(sha256(name)==checksum, "unexpected reference")
            z = read_npz(name)
            check(np.array_equal(z["rest"],model.j_template[:22].cpu().numpy()) and
                  z["native"].shape==(r["n"],201) and z["past"].shape==(20,201), "reference format")
            xs.append(np.concatenate([z["past"][-1:], z["native"]]))
        value = torch.as_tensor(np.concatenate(xs), device="cuda", dtype=torch.float32)
        heights, delta = per_frame(model, value, selected, *parts)
        error = max(error, float(delta.max()))
        for r,t in zip(group,np.split(heights,np.cumsum([len(v) for v in xs])[:-1])):
            result[r["case_id"]] = summary(t[1:],t[0])
        if i%384==0:
            print("REFERENCE",role,i,len(rows),error,flush=True)
    check(error<2.e-5 and len(result)==2112, "unexpected archived surface")
    groups = {}
    for g in ["all"]+sorted({r["group"] for r in rows}):
        ids = [r["case_id"] for r in rows if g in ("all",r["group"])]
        c = compare({k:result[k] for k in ids}, {k:new["cases"][k] for k in ids})
        groups[g] = c
        print("FLOOR_MESH",role,g,len(ids),c["before"]["deep"],c["after"]["deep"],
              len(c["added"]),len(c["cleared"]), c["after"]["hands"]["inherited"])
    binding = digest({k:v[1] for k,v in items.items()})
    record(root()/f"legacy_{role}.json", dict(rows=result,groups=groups,method=code("floor_mesh"),
           baseline=binding,revision=sha256(target),error_m=error),verify)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role",choices=ROLES)
    p.add_argument("--verify",action="store_true")
    args = p.parse_args()
    run(args.role,args.verify)
