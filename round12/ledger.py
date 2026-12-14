"""Case-level technical ledger. Keep semantic scores, geometry and human review separate."""
import argparse
import csv
import io
from collections import Counter, defaultdict

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json
from .metrics import risk
from .paths import root, code, record
from .plan import load, OOD
from .audit import verified


def quant(values):
    a = np.asarray(values, dtype=float)
    check(np.isfinite(a).all(), "nonfinite observation")
    return [round(v, 4) for v in np.percentile(a, [50,95,99,100]).tolist()] if len(a) else []


def first_fail(items, field):
    return next((t["phase"] for t in items if not t[field]), "ok")


def join(items, angle):
    stages = [r["phase"] for r in items]
    label = {"down": "cycle", "single": "single", "multi": "multi"}[stages[0]]
    check(stages == {"single":["single"], "multi":["multi"]*3,
                     "cycle":["down", "seated", "up"]}[label], "missing stage")
    known = all(t["task"] is not None for t in items)
    pose = all(t["structure"] for t in items)
    task = all(t["task"] for t in items) if known else None
    risky = angle > 90. or any(not t["safe"] for t in items)
    return dict(chain=items[0]["chain"], prefix=items[0]["prefix"], label=label,
                form=items[0]["form"], n=items[0]["n"], known=known,
                structure=pose, task=task, safe=not risky, direction=angle > 90.,
                yaw=angle, clean=task and not risky if known else None, technical=pose and not risky,
                first=first_fail(items, "structure"),
                baseline=all(t["study_task"] for t in items) if known else None)


def row_data(r, both, mesh, view):
    a = both["native"]
    bits = risk(a, mesh)
    check(abs(mesh["feet_m"]-view["feet_m"]) < 2.e-5 and
          abs(mesh["hands_m"]-view["hands_m"]) < 2.e-5, "LBS vs projected mesh")
    if r["action"] in OOD:
        check(a["task"] is None and both["study"]["task"] is None, "invented OOD rating")
    arm = a["shoulder"]
    return dict(id=r["case_id"], prefix=r["prefix"], chain=r["chain"], phase=r["phase"],
        form=r["form"], n=r["n"], key=r["action"], cue=r.get("cue"), turn=r["turn"],
        state=both["state"], intent=both["intent"], known=a["task"] is not None,
        entry=a["entry"], posture=a["posture"], structure=a["structure"], task=a["task"],
        study_task=both["study"]["task"], study_structure=both["study"]["structure"],
        upper_trigger=view["lower_support"] and not a["posture"],
        lower_support=view["lower_support"], side_conflict=a.get("other_side"),
        detail=a.get("complete"), performed=a.get("raw"), during=a.get("during"),
        end_y=a["hip_end_m"], active=a["target_frame"], travel_m=a["travel_m"],
        high=a["high_tail"], low=a["low_tail"], mid=a.get("middle"), yaw=a["yaw"],
        joint_m=a["seam_max_m"], root_m=a["seam_root_m"], seam_dps=a["seam_deg_s"],
        join=arm["join"], onset=arm["release"], peak=arm["peak"], late=arm["later"],
        peak_frame=arm["frame"], shoulder_side=arm["joint"], wrist_cm=arm["wrist_cm"],
        wrist_excursion=a["wrist_excursion_m"], warning=bits, safe=not any(bits.values()),
        clean=a["task"] and not any(bits.values()) if a["task"] is not None else None,
        contact=mesh)


def compile_role(role, cases):
    from .tracks import series
    folder = root()
    p = folder/("scores_"+role+".json")
    mask = folder/("mesh_"+role+".json")
    media = folder/"tracks"/role/"index.json"
    out, _ = verified(role)
    scores, surface, tracks = [load_json(f) for f in (p, mask, media)]
    check(scores["source"] == sha256(out/"complete.json") and scores["role"] == role and
          scores["methods"] == code("audit", "metrics") and
          surface["source"] == tracks["response"] == sha256(out/"responses.json") and
          surface["sha"] == sha256(mask.with_suffix(".npz")) and
          surface["methods"] == code("surface", "metrics") and
          tracks["method"] == code("tracks") and tracks["scores"] == sha256(p),
          "audit identity mismatch")
    stages, chains = {}, {}
    for key, rows in series(cases).items():
        items = []
        for r in rows:
            cid = r["case_id"]
            item = row_data(r, scores["rows"][cid], surface["cases"][cid], tracks["cases"][cid])
            stages[cid] = item
            items.append(item)
        chains[key] = join(items, scores["turns"][key])
    check(len(stages) == 1856 and len(chains) == 1088, "unexpected denominators")
    return dict(rows=stages, chains=chains, timing=scores["time"], role=role,
                identity=[sha256(f) for f in (p, mask, media)])


def rate(s, k):
    den = [r[k] for r in s if r[k] is not None]
    return [sum(den), len(den)]


def overview(items):
    a = list(items)
    yes = lambda k: sum(r[k] is True for r in a)
    warning = {k: sum(r["warning"][k] for r in a) for k in a[0]["warning"]}
    contact = {}
    for name in ("feet", "hands", "seat", "body"):
        m = [r["contact"] for r in a]
        contact[name] = dict(clips=sum(x[name+"5"] > 0 for x in m),
            frames=sum(x[name+"5"] for x in m), mild=sum(x[name+"1"] for x in m),
            inherited=sum(x[name+"5"] > 0 and x[name+"_past"] for x in m),
            late=sum(x[name+"_late"] > 0 for x in m), late_frames=sum(x[name+"_late"] for x in m),
            min_cm=round(min(x[name+"_m"] for x in m)*100., 3))
    return dict(n=len(a), frames=sum(r["n"] for r in a), entry=yes("entry"), end=yes("posture"),
                structure=yes("structure"), safe=yes("safe"), upper_trigger=yes("upper_trigger"),
                lower=yes("lower_support"), ood=sum(not r["known"] for r in a),
                ood_pose=sum(not r["known"] and r["structure"] for r in a),
                ood_clear=sum(not r["known"] and r["structure"] and r["safe"] for r in a),
                ood_wrist=quant([r["wrist_excursion"] for r in a if not r["known"]]),
                task=rate(a,"task"), clean=rate(a,"clean"), study=rate(a,"study_task"),
                detail=rate(a,"detail"), warning=warning, contact=contact,
                low=yes("low"), high=yes("high"), near=sum(t["contact"]["near"] >= 12 for t in a),
                quantiles={k: quant([r[k] for r in a]) for k in
                           ("join","onset","peak","late","yaw","travel_m","joint_m","root_m","seam_dps","end_y")})


def chain_stats(items):
    a = list(items)
    return dict(n=len(a), pose=sum(x["structure"] for x in a), task=rate(a, "task"),
                clean=rate(a, "clean"), study=rate(a, "baseline"), technical=sum(x["technical"] for x in a),
                turn=sum(x["direction"] for x in a), safe=sum(x["safe"] for x in a),
                first=dict(Counter(x["first"] for x in a)),
                yaw=quant([x["yaw"] for x in a]))


def overview_role(d):
    stages = list(d["rows"].values())
    chains = list(d["chains"].values())
    result = {phase:overview(t for t in stages if phase == t["phase"] or phase == "all")
              for phase in ("single", "multi", "down", "seated", "up", "all")}
    result["chains"] = {k:chain_stats(x for x in chains if x["label"] == k) for k in ("multi", "cycle")}
    result["forms"] = {str(i):dict(down=overview(t for t in stages if t["phase"]=="down" and t["form"]==i),
                                    chain=chain_stats(t for t in chains if t["label"]=="cycle" and t["form"]==i))
                       for i in range(4)}
    for phase in ("single","multi","down","seated","up"):
        result[phase]["seconds"] = {str(n//30):overview(t for t in stages if t["phase"]==phase and t["n"]==n)
                                      for n in (90, 180)}
    result["chain_seconds"] = {str(n//30):chain_stats(x for x in chains if x["label"]=="cycle" and x["n"]==n)
                               for n in (90,180)}
    # The wording matched pairs share the same noise, length and history; do not count them as independent.
    down = [t for t in stages if t["phase"]=="down"]
    result["routing"] = {str(k):dict(n=len(c), low=sum(t["low"] for t in c), high=sum(t["high"] for t in c),
                    end_y=quant([u["end_y"] for u in c]), task=sum(t["task"] for t in c),
                    deep=sum(t["warning"]["feet"] or t["warning"]["hands"] for t in c))
                         for k in sorted({t["intent"] for t in down})
                         for c in [[u for u in down if u["intent"]==k]]}
    for k in ("bad_history", "good_history"):
        up = [t for t in stages if t["phase"]=="up" and t["entry"]==(k=="good_history")]
        result[k] = dict(n=len(up), peak=sum(t["warning"]["shoulder_any"] for t in up),
                         standing=sum(t["state"]==1 for t in up), end=sum(t["high"] for t in up),
                         task=sum(t["task"] for t in up))
    result["actions"] = {}
    for action in sorted({r["key"] for r in stages if r["phase"]=="single"}):
        s = [r for r in stages if r["phase"]=="single" and r["key"]==action]
        result["actions"][action] = dict(n=len(s), structure=sum(r["structure"] for r in s),
                                   raw=rate(s,"performed"), task=rate(s,"task"),
                                   detail=rate(s,"detail"), lower=sum(r["lower_support"] for r in s),
                                   side=rate(s,"side_conflict"), clean=rate(s,"clean"))
    return result

def compare(a, b):
    """Pair at the first history, carry the entire dependent chain through the bootstrap."""
    check(set(a) == set(b) and a, "unmatched arms")
    groups = defaultdict(list)
    for key, (prefix, hit) in a.items():
        check(b[key][0] == prefix and hit is not None and b[key][1] is not None, "unmatched subject")
        groups[prefix].append((int(hit), int(b[key][1])))
    raw = np.array([v for k in sorted(groups) for v in groups[k]], int)
    win = (raw[:,0] > raw[:,1]).sum()
    lose = (raw[:,0] < raw[:,1]).sum()
    area = np.array([[sum(x-y for x,y in v),len(v)] for k in sorted(groups) for v in [groups[k]]])
    idx = np.random.default_rng(1214).integers(len(area), size=(5000, len(area)))
    draws = area[idx].sum(axis=1)
    ci = np.percentile(100.*draws[:,0]/draws[:,1], [2.5,97.5])
    return dict(n=len(a), clusters=len(groups), r11=int(raw[:,0].sum()), r6=int(raw[:,1].sum()),
                gain=int(win), loss=int(lose), points=round(100.*float(win-lose)/len(a),2),
                interval=np.round(ci,2).tolist())


def paired(a, b):
    inputs = {}
    for label, phase, field in (
        ("single","single","task"), ("single_clean","single","clean"), ("single_pose","single","structure"),
        ("multi","multi","task"), ("multi_chain","multi","task"), ("multi_clean_chain","multi","clean"),
        ("down","down","task"), ("down_clean","down","clean"),
        ("hold","seated","structure"), ("seated","seated","task"), ("up","up","task"),
        ("cycle_chain","cycle","task"), ("cycle_clean_chain","cycle","clean"),
        ("cycle_structure_chain","cycle","structure")):
        block, col = ("chains","label") if label.endswith("_chain") else ("rows","phase")
        inputs[label] = compare(*[{k:(r["prefix"],r[field]) for k,r in d[block].items()
                                 if r[col]==phase and r[field] is not None} for d in (a,b)])
    return inputs


def intervention(role, formal):
    p = root()/"intervention"/role/"complete.json"
    d = load_json(root()/("explain_"+role+".json"))
    check(d["code"] == code("explain","metrics","surface") and d["identity"] == sha256(p) and
          len(d["rows"]) == 256, "incomplete diagnosis")
    from round3.intent import EXPRESS, CHANGE
    arms = {EXPRESS:"express", CHANGE:"change"}
    for key, pair in d["rows"].items():
        r = formal["rows"][key]
        obs = pair[arms[pair["observed"]]]
        check(pair["observed"] == r["intent"] and r["phase"] == "down" and obs["task"] == r["task"] and
              obs["post"]["unsafe"] == (r["warning"]["feet"] or r["warning"]["hands"]),
              "unmatched diagnostic replay")
    result = {}
    for arm in arms.values():
        for form in range(-1, 4):
            items = [v[arm] for k,v in d["rows"].items() if form==-1 or formal["rows"][k]["form"]==form]
            check(len(items) == (256 if form==-1 else 64), "wrong intervention cell")
            result[arm+("_all" if form==-1 else "_T"+str(form+1))] = {
                "n":len(items), "height":quant([x["end"] for x in items]),
                "peak":quant([x["peak"] for x in items]), "seam_no_anchor_m":quant([x["cost_m"] for x in items]),
                **{k:sum(x[k] for x in items) for k in ("seated","high","task","seam","turn")},
                **{stage:dict(unsafe=sum(x[stage]["unsafe"] for x in items),
                             late=sum(x[stage]["late"] for x in items),
                             foot_m=quant([x[stage]["foot"] for x in items]),
                             palm_m=quant([x[stage]["palm"] for x in items]))
                   for stage in ("pre","post")}}
    return result


def sheet(roles, plan, verify):
    buf = io.StringIO(newline="")
    prompts = {r["case_id"]:r["text"] for r in plan["rows"]}
    writer = None
    for role,d in roles.items():
        for k,r in d["rows"].items():
            row = dict(role=role, english=prompts[k])
            row.update({x:y for x,y in r.items() if x not in ("warning","contact")})
            row.update({"risk_"+x:y for x,y in r["warning"].items()})
            row.update({"mesh_"+x:y for x,y in r["contact"].items()})
            if not writer:
                writer = csv.DictWriter(buf, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    f = root()/"cases.csv"
    data = buf.getvalue().encode("utf-8-sig")
    if not verify:
        with f.open("xb") as fp:
            fp.write(data)
    check(f.read_bytes() == data, "spreadsheet drift")
    return sha256(f)


def run(verify=False):
    from .tracks import ORDER
    plan = load()
    roles = {name:compile_role(name, plan["rows"]) for name in ORDER}
    overview_data = {k:overview_role(d) for k,d in roles.items()}
    restart = load_json(root()/"restart.json")
    for i in (0,1):
        check(restart[ORDER[i]]["before"]==roles[ORDER[i]]["timing"], "different benchmark")
    compare_data = {k:paired(roles[ORDER[i]], roles[ORDER[i+2]]) for i,k in enumerate(("A","B"))}
    checks = {k:intervention(k,roles[k]) for k in ORDER[:2]}
    detail = root()/"ledger.json"
    record(detail, roles, verify)
    output = dict(plan=plan["sha256"], records=sha256(detail), sheet=sheet(roles, plan, verify),
                  roles=overview_data, timing={k:v["timing"] for k,v in roles.items()}, restart=restart,
                  method=code("ledger"), paired=compare_data, diagnosis=checks)
    record(root()/"summary.json", output, verify)
    for k,s in overview_data.items():
        print("SUMMARY", k, s["single"]["task"], s["chains"]["multi"]["task"],
              s["down"]["task"], s["chains"]["cycle"]["task"],
              s["chains"]["cycle"]["clean"], s["all"]["warning"])
    print("LEDGER_OK", output["records"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
