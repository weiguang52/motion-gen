"""Open each native motion, verify its parent and study the entire release, not just the seam."""
import argparse
from pathlib import Path

import numpy as np

from round1.codec import check, sha256, read_npz, decode201
from round3.metrics import smooth
from round3.protocol import load_json, write
from round4.baselines import PROTOCOL, datasets
from round5.clean import digest
from round5.rig import rebase
from round7.compare import pair_ci
from round7.metrics import evaluate
from round8.audit import absolute
from round8.stability import aggregate, delta
from round9.measures import score_rows
from round10 import measures as prior
from round10.audit import paired
from round10.direction import angle_evidence
from round10.metrics import measure, stats
from .paths import root, SEEDS, tenth, code
from .bridge import roster, fingerprint
from .surface import folder
from .onset import observe, stats as angular

ROLES = tuple(f"r{v}_{s}" for v in (6, 8, 9, 10, 11) for s in SEEDS)


def base(role):
    check(role in ROLES, "unknown role")
    return root()/"http"/role if role.startswith("r11_") else prior.base(role)


def source(role, tag):
    if role.startswith("r11_"):
        return folder(role, tag)/"serialized.json"
    return prior.source(role, tag)


def archive(role, tag):
    if role.startswith("r11_"):
        return load_json(source(role, tag))
    return prior.archive(role, tag)


def verify(role, tag, rows, past):
    path = source(role, tag)
    data = archive(role, tag)
    here = base(role)/"surface"
    surf = load_json(here/(tag+".json"))
    check(surf["sha256"] == sha256(here/(tag+".npz")) and surf["source"] == sha256(path)
          and data["protocol"] == PROTOCOL and data["variant"] == role and data["eval_set"] == digest(rows)
          and surf["hand_error_m"] < 2.e-5 and data["fk_max_mm"] < .1, "changed export")
    ids = {r["case_id"] for r in rows}
    check(ids == set(data["sha256"]) == set(data["scores"]["normalized"]) == set(data["scores"]["native"])
          and len(ids) == len(rows), "missing responses")
    previous = {}
    for r in rows:
        k = r["case_id"]
        f = path.parent/"motions"/(k+".npz")
        check(sha256(f) == data["sha256"][k], "changed archive")
        hist = past[r["prefix_id"]]
        before = hist["hy"] if r.get("turn", 1) == 1 else previous[r["chain"]]
        z = read_npz(f)
        expected = rebase(before, hist["rest_joints"], z["rest"])[0]
        check(len(z["native"]) == r["future_frames"] and np.max(np.abs(z["past"]-expected)) < 1.e-5,
              "wrong request history")
        norm = rebase(z["native"], z["rest"], hist["rest_joints"])[0]
        if tag in ("turns", "stability"):
            previous[r["chain"]] = norm[-20:].copy()
        task = {"crossed": "primary", "stability": "turns"}.get(tag, tag)
        for name, start, motion, rig in (("normalized", before, norm, hist["rest_joints"]),
                                         ("native", z["past"], z["native"], z["rest"])):
            result = evaluate(np.concatenate([start, motion]), r, rig, task)
            stored = data["scores"][name][k]
            check(all(result[t] == stored[t] for t in ("success", "continuous_success", "seam_ok")),
                  "independent export mismatch")
        check(fingerprint(before) == data["mesh"][k]["input_hash"], "wrong chain hash")
    return data, surf


def activity(rows,data,role,trial):
    """Only landmark proxies. Do not infer support forces or torso mass."""
    out={}
    motions=folder(role,"turns",trial)/"motions"
    for r in rows:
        if not r.get("standing"):
            continue
        cid=r["case_id"]
        path=motions/(cid+".npz")
        check(sha256(path)==data["sha256"][cid],"unexpected standing clip")
        z=read_npz(path)
        j=decode201(np.concatenate((z["past"][-1:],z["native"])),z["rest"])["joints"].astype(float)
        xz=j[:,:,[0,2]]
        def radius(a):
            return 100.*float(np.linalg.norm(a[1:]-a[:1],axis=-1).max())
        foot=xz[:,[7,8,10,11]]
        tip=np.linalg.norm(foot[1:]-foot[:1],axis=-1)
        low=j[:,[7,8,10,11],1]<.095
        near=low[1:]&low[:-1]
        step=np.linalg.norm(np.diff(foot,axis=0),axis=-1)*30.
        out[cid]=dict(hip_cm=radius(xz[:,0]),trunk_cm=radius(xz[:,9]-xz[:,0]),
                 wrist_cm=radius(xz[:,21]-xz[:,17]),foot_cm=100.*float(tip.max()),
                 low_speed_cm_s=100.*float(np.quantile(step[near],.95)) if near.any() else None,
                 low_pairs=int(near.sum()))
    check(len(out)==16,"standing chain coverage")
    def reduce(key):
        values=[row[key] for row in out.values() if row[key] is not None]
        return np.percentile(values,[50,95,100]).tolist() if values else None
    return dict(n=len(out),cases=out,values={key:reduce(key) for key in next(iter(out.values()))})



def totals(role,all_rows,past):
    if not role.startswith("r11_"):
        # Frozen controls were already rescored from NPY in Round 10.
        previous = load_json(tenth()/(role+".json"))
        for k in all_rows:
            check(previous["groups"][k]["sha256"] == sha256(source(role,k)), "control changed")
        return previous
    else:
        directory=root()/"bypass"/role.split("_")[1]
        meta=load_json(directory/"summary.json")
        identity=load_json(base(role)/"identity.json")
        check(identity["adapter"]==meta["model"] and identity["code"]==meta["code"] and
              identity["lock"]==sha256(root()/"selection.json"),"different offline model")
        for f,expected in meta["hashes"].items():
            check(sha256(directory/f)==expected,"changed bypass")
        bypass={k:meta[k] for k in ("n","equal","semantic")}
    out=dict(bypass=bypass,groups={})
    for tag,rows in all_rows.items():
        d,surf=verify(role,tag,rows,past)
        z=dict(sha256=sha256(source(role,tag)))
        for name in ("normalized","native"):
            z[name]=score_rows(tag,rows,d["scores"][name],d.get("mesh"))
        if surf:
            z["mesh"]=surf["stats"]["all"]
            z["absolute"]=absolute(tag,rows,d["scores"]["normalized"],surf,base(role)/"surface")
        if tag=="turns":
            z["standing"]=activity(rows,d,role,"http")
        out["groups"][tag]=z
        print("SCORED",role,tag,z["normalized"]["passed"],z["native"]["passed"],flush=True)
    return out


def contrast(rows,tag,old,new):
    a,b=[archive(k,tag)["scores"]["normalized"] for k in (old,new)]
    def compare(series):
        u,v=[np.asarray([int(d[r["case_id"]]["continuous_success"]) for r in series]) for d in (a,b)]
        return dict(before=int(u.sum()),after=int(v.sum()),n=len(u),
                    gain=int((v>u).sum()),loss=int((u>v).sum()))
    if tag=="stability":
        x,y=[aggregate(rows,s) for s in (a,b)]
        return delta(x["per_seed"],y["per_seed"])
    if tag in ("primary","swap"):
        full=[r for r in rows if r["condition"]=="express"]
        side=[r for r in full if r["action"].endswith(("_l","_r"))]
        return dict(expression=compare(full),uncertainty=pair_ci(full,a,b,None),side=compare(side))
    return dict(overall=compare(rows),uncertainty=pair_ci(rows,a,b,None))


def movement(role, tag, rows, past):
    doc = archive(role, tag)
    data, near, direction = {}, {}, {}
    last = {}
    for r in rows:
        key, act = r["case_id"], r["action"]
        f = folder(role, tag)/"motions"/(key+".npz")
        check(sha256(f) == doc["sha256"][key], "different motion")
        z = read_npz(f)
        h = past[r["prefix_id"]]
        rest, x = z["rest"], z["native"]
        before = last[r["chain"]] if r.get("turn", 1)>1 else h["hy"]
        origin = rebase(before, h["rest_joints"], rest)[0]
        if "past" in z:
            check(np.max(np.abs(z["past"]-origin)) < 1.e-5, "different history")
            origin = z["past"]
        if tag in ("turns", "stability"):
            last[r["chain"]] = rebase(x[-20:], rest, h["rest_joints"])[0]
        check(len(x) == r["future_frames"], "wrong duration")
        data[key] = dict(action=act, **observe(np.concatenate((origin, x)), rest))
        if act.startswith(("wave_", "point_")):
            obs = measure(x[:, 75:135], rest, act)
            ok = [doc["scores"][s][key]["continuous_success"] for s in ("normalized", "native")]
            near[key] = dict(**obs, task=act, length=len(x), seed=r["seed"], prefix=r["prefix_id"],
                             group=r.get("group", r["prefix_id"]), score=ok[0], display=ok[1],
                             joint=ok[1] and obs.get("single", obs.get("full")))
        if act == "diagonal":
            d = decode201(x, rest)
            j, q = d["joints"].astype(float), d["pose_mats"].astype(float)
            u = smooth((j-j[:, 9:10])@(q[:, 0]@q[:, 3]@q[:, 6]@q[:, 9]))
            evidence = angle_evidence(u[:, 20]-u[:, 16])
            check((evidence["reason"] == "hit") == bool(doc["scores"]["native"][key]["action_ok"]),
                  "diagonal test drift")
            direction[key] = evidence
    check(len(data) == len(rows), "missing onset measurements")
    groups = {}
    for k in ("wave", "point", "wave_l", "wave_r", "point_l", "point_r"):
        action = k.split("_")[0]
        values = [r for r in near.values() if r["task"].startswith(k)]
        if not values:
            continue
        for n in [None, *sorted({r["length"] for r in values})]:
            a = values if n is None else [v for v in values if v["length"] == n]
            name = k if n is None else f"{k}_{n}"
            groups[name] = dict(stats(a)[action], **{t: sum(int(r[t]) for r in a)
                                for t in ("score", "display", "joint")})
        groups[k]["shoulder"] = angular([data[u] for u in near if near[u]["task"].startswith(k)])
    if tag == "crossed":
        check(groups["wave"]["n"] == groups["point"]["n"] == 128, "incomplete sided evidence")
    return dict(by_action=groups, items=near, shoulder=angular(list(data.values())),
                all_items=data, direction=direction, parent=sha256(source(role, tag)))


def run(roles, verify):
    cases, past = roster(), datasets()[1]
    out = root()/"measures"
    out.mkdir(exist_ok=True)
    for role in roles:
        f = out/(role+".json")
        check(f.exists() == verify, "new scores or explicit verification required")
        report = totals(role, cases, past)
        details = {tag: movement(role, tag, rows, past) for tag, rows in cases.items()}
        series = [item for d in details.values() for item in d["all_items"].values()]
        check(len(series) == 2016, "incomplete regression")
        both = dict(summary=report, motion=details, shoulder=angular(series),
                    logic=code("measures", "onset"), role=role)
        if verify:
            check(load_json(f) == both, "different re-evaluation")
        else:
            write(f, both)
        print("ACTUAL", role, both["shoulder"]["release_events"], both["shoulder"]["peak_events"],
              both["shoulder"]["release"], flush=True)


def compare(verify):
    data = {}
    cases = roster()
    for role in ROLES:
        res = load_json(root()/"measures"/(role+".json"))
        check(res["logic"] == code("measures", "onset") and all(
            res["motion"][t]["parent"] == sha256(source(role,t)) for t in cases), "different scoring")
        data[role] = res
    analysis = {}
    for k in ROLES[-2:]:
        diff = {}
        for prev in ROLES[:-2]:
            if k.split("_")[-1] != prev.split("_")[-1]:
                continue
            scores = {t: contrast(cases[t], t, prev, k) for t in ("primary","swap","crossed","stability")}
            extra = {}
            for tag in ("crossed", "swap", "stability"):
                left, right = [data[r]["motion"][tag]["items"] for r in (prev,k)]
                unit = "seed" if tag == "stability" else "group"
                for task, label in (("wave", "full"), ("point", "single")):
                    if tag == "stability" and task == "point":
                        continue
                    extra[tag+"_"+task] = {q: paired(left, right, unit, q, task) for q in ("score", label, "joint")}
            diff[prev] = dict(scores=scores, paired=extra)
        analysis[k] = diff
    target = root()/"paired.json"
    check(verify == target.exists(), "different stage")
    if verify:
        check(analysis == load_json(target), "comparison changed")
    else:
        write(target, analysis)
    print("PAIRED_OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roles", nargs="*")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    check(set(a.roles) <= set(ROLES), "unknown model")
    run(a.roles, a.verify) if a.roles else compare(a.verify)
