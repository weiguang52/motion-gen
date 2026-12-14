"""Paired floor task replay, scoring the same primary, swap, challenge and turn sets."""
import argparse
from collections import defaultdict

import numpy as np

from round1.codec import check, sha256, read_npz
from round3.protocol import load_json
from round5.clean import digest
from round5.loopback import cases
from round7.metrics import evaluate
from round11.blind import check_clip
from round11.onset import observe, stats
from round12.histories import rigs
from round12.metrics import native
from .audit import verified, motion, verify_flow
from .capture import prior_rows
from .paths import root, floor_dir, ROLES, code, record


def rating(z, row, h):
    item, tag = row["item"], row["group"]
    if tag == "blind":
        info = check_clip(z, item, h)
        return dict(shoulder=info["shoulder"], ok=None, support=info["floor"], seam=info["seam"])
    x = np.concatenate((z["past"], z["native"]))
    group = {"crossed":"primary", "stability":"turns"}.get(tag, tag)
    a = evaluate(x, item, z["rest"], group)
    return native(dict(shoulder=observe(x, z["rest"]), ok=a["continuous_success"],
                       support=a["floor"], seam=a["seam_ok"], yaw=a["yaw_max_deg"],
                       standing=a.get("standing_s"), ground=a["bad_ground"]))


def archive(parent, rows):
    old = {}
    groups = defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row["item"])
    for tag, values in groups.items():
        if tag == "blind":
            path = floor_dir()/"private"/parent
            saved = load_json(path/"received.json")
            check(saved["role"]==parent and saved["plan"]==digest(values), "wrong blind deck")
            for k, d in saved["files"].items():
                old[tag+"_"+k] = (path/(k+".npz"), d["sha256"], d["source"], None)
        else:
            path = floor_dir()/"http"/parent/tag
            saved = load_json(path/"serialized.json")
            check(saved["variant"]==parent and saved["eval_set"]==digest(values), "wrong comparison")
            for k, checksum in saved["sha256"].items():
                old[tag+"_"+k] = (path/"motions"/(k+".npz"), checksum, saved["mesh"][k]["input_hash"],
                                   saved["scores"]["native"][k]["continuous_success"])
    check(set(old)=={r["case_id"] for r in rows}, "partial archive")
    return old


def run(role, verify):
    out, data = verified(role, "restart")
    parent = data["identity"]["parent"]
    rows = prior_rows()
    check(digest(rows)==load_json(out/"complete.json")["plan"] and
          set(data["rows"])=={r["case_id"] for r in rows}, "incomplete floor audit")
    old = archive(parent, rows)
    past, (rig, display) = cases()[1], rigs()
    scores, groups = {}, defaultdict(list)
    expected = previous = None
    for i, r in enumerate(rows):
        cid, group = r["case_id"], r["group"]
        info = data["rows"][cid]
        z = motion(out, cid, info)
        hist = past[r["prefix"]]
        if r["turn"]==1:
            expected, previous = hist["hy"], None
        else:
            check(previous==r["chain"]+"-"+str(r["turn"]-1), "wrong predecessor")
        norm, _ = verify_flow(z, expected, r, info, role, rig, display, data["identity"], previous)
        expected, previous = norm[-20:].copy(), cid
        path, checksum, src, passed = old[cid]
        check(sha256(path)==checksum and (r["turn"]>1 or src==info["input"]), "unpaired origin")
        reference = read_npz(path)
        a, b = rating(reference, r, hist), rating(z, r, hist)
        check(a["ok"]==passed, "legacy scoring drift")
        item = r["item"]
        scores[cid] = dict(before=a, after=b, group=group, action=item["action"],
                           identical=np.array_equal(reference["native"], z["native"]),
                           route=info["route"])
        groups[group].append(cid)
        if group in ("primary","swap"):
            groups[group+"_"+item["condition"]].append(cid)
        if group!="blind":
            groups["core"].append(cid)
        if (i+1)%320==0:
            print("FLOOR", role, i+1, flush=True)
    report = {}
    for k, ids in groups.items():
        g = [scores[cid] for cid in ids]
        result = dict(n=len(ids), identical=sum(x["identical"] for x in g))
        for label in ("before","after"):
            s = [q[label] for q in g]
            result[label] = dict(ok=None if k=="blind" else sum(x["ok"] for x in s),
               seam=sum(x["seam"] for x in s), support=sum(x["support"] for x in s),
               turn=sum(x.get("yaw", 0.)>90. for x in s), shoulders=stats([x["shoulder"] for x in s]))
        result.update(wins=sum(bool(x["after"]["ok"] and not x["before"]["ok"]) for x in g),
                      losses=sum(bool(x["before"]["ok"] and not x["after"]["ok"]) for x in g))
        report[k] = result
        print(k, len(ids), result["before"]["ok"], result["after"]["ok"],
              result["after"]["seam"], result["after"]["shoulders"]["peak_events"], result["identical"])
    record(root()/("floor_"+role+".json"), dict(source=sha256(out/"complete.json"),
           groups=report, rows=scores, method=code("floor","audit")), verify)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ROLES)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    run(args.role, args.verify)
