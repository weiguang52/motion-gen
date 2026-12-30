"""Additional diagnostics for the locked cohorts. Dictionaries key by phase or initial history."""
import argparse
from collections import Counter, defaultdict

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json
from .audit import verified, motion
from .ledger import quant, rate
from .paths import root, record, code, ROLES
from .plan import load, SIT


def cross(a, b, cases):
    left = verified(a)
    right = verified(b)
    check(left[1]["identity"]["adapter"] != right[1]["identity"]["adapter"], "same training seed")
    differences = defaultdict(list)
    for r in cases:
        key = r["case_id"]
        x, y = [motion(out, key, d["rows"][key]) for out, d in (left, right)]
        if r["turn"] == 1:
            check(np.array_equal(x["history"],y["history"]), "unpaired initial history")
        differences[r["phase"]].append(1000.*float(abs(x["joints"]-y["joints"]).max()))
    return {k:quant(vals) for k,vals in differences.items()}


def classify(d, f, rig):
    values = list(d["rows"].values())
    flagged = [r for r in values if r["warning"]["shoulder_any"]]
    markers = [r for r in values if r["warning"]["seam"]]
    peak = max(values, key=lambda r:max(r["peak"],r["join"]))
    out = dict(bad_join=[r["id"] for r in markers],
               angular=quant([r["seam_dps"] for r in values]),
               worst=dict(id=peak["id"],frame=peak["peak_frame"] if peak["peak"]>=peak["join"] else 0,
                          deg_s=max(peak["join"],peak["peak"])),
               spike_total=len(flagged), spike_exit=dict(Counter(str(r["state"]) for r in flagged
                                                                  if r["phase"]=="up")),
               ultra=[r["id"] for r in flagged], inherited={}, actual={}, path={})
    for phase in ("single","multi","down","seated","up"):
        s = [r for r in values if r["phase"]==phase]
        a = [r for r in s if r["entry"]]
        cv = [r for r in a if r["structure"]]
        ood = [r for r in s if not r["known"]]
        out["actual"][phase] = dict(n=len(a), structure=len(cv), ood=len(ood),
            pose_ood=sum(r["structure"] for r in ood), ood_lower=sum(r["lower_support"] for r in ood),
            task=rate(a,"task"), clean=rate(a,"clean"), safe=sum(t["safe"] for t in s),
            complete_valid=rate(cv,"task"), full=rate(cv,"detail"),
            exceed_join=sum(r["join"]>1000. for r in s), later=sum(r["late"]>1000. for r in s),
            height_trigger=dict(Counter(r["key"] for r in s if r["upper_trigger"])),
            clear_foot=sum(r["contact"]["feet5"]==0 for r in cv),
            clear_hands=sum(r["contact"]["hands5"]==0 for r in cv),
            both=sum(r["contact"]["feet5"]>0 and r["contact"]["hands5"]>0 for r in s),
            n_low=sum(t["low"] for t in s), low_near=sum(t["low"] and t["contact"]["near"]>=12 for t in s))
        out["inherited"][phase] = {}
        for area in ("feet","hands"):
            bad = [r for r in s if r["warning"][area]]
            out["inherited"][phase][area] = dict(total=len(bad),
                inherited=sum(r["contact"][area+"_past"] for r in bad),
                later=sum(r["contact"][area+"_late"]>0 for r in bad),
                duration=quant([r["contact"][area+"5"]/30. for r in bad]))
    by_route = defaultdict(list)
    for t in values:
        if t["phase"]=="down":
            # Record what reached the encoder; do not infer route by hand from the caption.
            info = f["rows"][t["id"]]
            check(info["route"]["effective"]==SIT[t["form"]], "rewritten descent")
            by_route[str(t["form"])].append(t)
    for label, items in sorted(by_route.items()):
        check(len({t["intent"] for t in items})==1, "variable route")
        dps = [f["rows"][t["id"]]["meta"]["shift_m"] for t in items]
        out["path"][label] = dict(intent=items[0]["intent"], roll_m=quant(dps),
            end_y=quant([t["end_y"] for t in items]), first_12=quant([t["active"] for t in items
                                                                    if t["active"] is not None]),
            mid_fail=sum(t["low"] and t["mid"]<4 for t in items),
            support=sum(t["lower_support"] for t in items), clear=sum(t["safe"] for t in items),
            ground=sum(t["low"] and t["contact"]["near"]>=12 for t in items),
            hits_3s=sum(t["task"] for t in items if t["n"]==90),
            hits_6s=sum(t["task"] for t in items if t["n"]==180))
    with np.load(rig, allow_pickle=False) as data:
        start = np.stack([data[k] for k in sorted(data.files) if k.startswith("S")])
        check(start.shape==(16,20,4), "bad histories")
        out["source_min_cm"]=(start.min(axis=(0,1))*100.).tolist()
        out["source_deep"]=(start.min(1)<-.05).sum(0).tolist()
        # Diagnostic stratum only. No filtering of the primary cohort or resampling.
        clear = [k for k in sorted(data.files) if k.startswith("S") and data[k][:,1:3].min()>=-.05]
        s = [r for r in values if r["prefix"] in clear and r["phase"]=="down"]
        transfer = [r for r in s if r["intent"]==3]
        out["sensitivity"] = dict(prefix=clear, full=rate(s,"task"), clean=rate(s,"clean"),
            foot=sum(r["warning"]["feet"] for r in s), hand=sum(r["warning"]["hands"] for r in s),
            switched=len(transfer), both=sum(r["warning"]["feet"] and r["warning"]["hands"]
                                              for r in transfer))
        # Preserve counts of landing frames as well as clip-level extremes.
        for phase,u in out["actual"].items():
            ts = [r for r in values if r["phase"]==phase]
            endings = np.stack([data[r["id"]][-15:] for r in ts])
            u["last_foot"]=int((endings[:,:,2].min(1)<-.05).sum())
            u["last_hand"]=int((endings[:,:,1].min(1)<-.05).sum())
    return out


def mechanism(role):
    summary = load_json(root()/("explain_"+role+".json"))["rows"]
    out = {}
    for key in ("express", "change"):
        s = [r[key] for r in summary.values()]
        out[key] = dict(n=len(s), clean=sum(r["task"] and not r["post"]["unsafe"] and
                       r["peak"]<=1000. and not r["turn"] for r in s),
                       noisy_if_shifted=sum(r["cost_m"]>.085 for r in s),
                       pre_to_post=dict(Counter(str(int(r["pre"]["unsafe"]))+str(int(r["post"]["unsafe"])) for r in s)))
    return out


def run(verify=False):
    p = root()
    summary = load_json(p/"summary.json")
    check(sha256(p/"ledger.json")==summary["records"], "unexpected ledger")
    ledger = load_json(p/"ledger.json")
    rows = load()["rows"]
    data = dict(details={}, mechanism={}, drift_mm={}, binding=sha256(p/"summary.json"),
                method=code("breakdown"))
    for role in ROLES:
        _, http = verified(role)
        data["details"][role] = classify(ledger[role],http,p/("mesh_"+role+".npz"))
        if role.startswith("r11"):
            data["mechanism"][role] = mechanism(role)
    for offset,key in ((0,"r6"),(2,"r11")):
        drift = cross(*ROLES[offset:offset+2], rows)
        data["drift_mm"][key]=drift
        print("CROSS_SEED", key, drift)
    record(p/"diagnostics.json",data,verify)
    print("DIAGNOSTICS_OK", data["binding"])


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--verify", action="store_true")
    run(a.parse_args().verify)
