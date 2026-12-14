"""Show every held-text route intervention separately from the unforced full-chain samples."""
import argparse
import base64
from collections import defaultdict

import numpy as np

from round1.codec import check, sha256
from round3.intent import EXPRESS, CHANGE
from round3.protocol import load_json
from round7.video import limbs
from .audit import verified, motion
from .metrics import evaluate, DEEP, risk
from .movies import parse, bounds
from .package import ROUTES, TEMPLATE, render, snapshot
from .paths import root, record, code
from .plan import load
from .tracks import ORDER, encode

NAMES = {EXPRESS:"表达", CHANGE:"切换"}
ARMS = {EXPRESS:"express", CHANGE:"change"}


def archive(role):
    d = root()/"intervention"/role
    manifest = load_json(d/"complete.json")
    doc = load_json(root()/("explain_"+role+".json"))
    check(doc["identity"]==sha256(d/"complete.json") and doc["code"]==code("explain","metrics","surface"),
          "diagnostic archive")
    index = {(r["cid"],r["forced"]):(d/f"response_{int(i):04d}.npy",r)
             for i,r in manifest["rows"].items()}
    check(len(index)==512 and len(doc["rows"])==256, "wrong intervention coverage")
    return index,doc["rows"],verified(role)


def render_one(source, row, kind, parts, data):
    idx,doc,_ = data
    cid = row["case_id"]
    path,m = idx[(cid,kind)]
    value = doc[cid][ARMS[kind]]
    check(sha256(path)==m["sha"], "diagnostic SHA mismatch")
    x = np.load(path,allow_pickle=False)
    if m["base"]==kind:
        check(np.array_equal(source["native"],x), "different nominal clip")
    seq = np.concatenate((source["past"],x))
    raw,lows,_ = encode(seq,source["rest"],parts)
    a = evaluate(seq,source["rest"],row)
    y = lows[20:]
    mesh = {}
    for i,(k,label) in enumerate((("hands","palm"),("feet","foot"))):
        z = value["post"][label]
        check(abs(float(y[:,i].min())-z)<2.e-5, "vertex mismatch")
        mesh.update({k+"_m":z,k+"5":int(z<DEEP),k+"_at":int(y[:,i].argmin())})
    check(value["task"]==a["task"] and value["seam"]==a["seam"], "different diagnosis")
    peak = a["shoulder"]
    item = dict(n=row["n"],contact=mesh,warning=risk(a,mesh),entry=a["entry"],posture=a["posture"],
        phase="down",task=a["task"],peak=peak["peak"],join=peak["join"],
        peak_frame=peak["frame"],yaw=a["yaw"])
    return raw,item,m


def comparison(row, assets, parts, clear):
    cid = row["case_id"]
    seq,stats,names,sha = [],[],[],[]
    for j,role in enumerate(ORDER[:2]):
        data = assets[role]
        out,resp = data[2]
        z = motion(out,cid,resp["rows"][cid])
        for kind in (EXPRESS,CHANGE):
            raw,item,meta = render_one(z,row,kind,parts,data)
            seq.append(raw)
            stats.append(item)
            name = "R11 "+"AB"[j]+" · "+NAMES[kind]
            normal = meta["base"]==kind
            names.append((name+(" ★" if normal else ""),"原始路由" if normal else "仅改意图"))
            sha.append(meta["sha"])
    x = np.stack(seq)
    check(all(np.array_equal(a[:20],x[0,:20]) for a in seq) and x.shape==(4,20+row["n"],346),
          "intervention history mismatch")
    p, lows, _, yaw, _, _, _ = parse(x)
    panels,risks = [],set()
    for i,(name,note) in enumerate(names):
        s = snapshot(stats[i],yaw[i],20)
        panels.append(dict(label=name,note=note,stats=[s]))
        for tag,val in (("seam",not s["seam"]),("shoulder",s["arm"]),("depth",s["hands"] or s["feet"]),
                        ("turn",s["turn"])):
            if val:
                risks.add(tag)
    pid = row["prefix"]
    key = "D"+row["chain"][1:]
    title = pid+" · T"+str(row["form"]+1)+" · 采样 "+str(row["seed"])
    surface = "历史手脚无深穿" if pid in clear else "历史已有深穿"
    return dict(id=key,kind="D",formal=row["chain"],frames=len(seq[0]),box=bounds(p,lows),prefix=pid,
        title=title,search=" ".join((key,title,row["text"],surface,"坐到地上")),cuts=[20],
        parts=[dict(n=row["n"],stage="下降",cn="坐到地上",text=row["text"])],
        panels=panels,risks=sorted(risks),ood=False,inputs=sha,motion=surface,
        note="★ 标出原路由。左列强制表达，右列强制切换，A、B 使用各自同一份历史、原句与采样种子。"
             "检查同一句话下的根与腿、手脚高度，以及终点是否真正稳定。此页内嵌诊断动画，右上角 MP4 返回未经强制的闭环对照。",
        bin=base64.b64encode(x.tobytes()).decode("ascii"))


def run(verify):
    plan=load()
    assets={k:archive(k) for k in ORDER[:2]}
    diagnostics=load_json(root()/"diagnostics.json")
    clear=set(diagnostics["details"][ORDER[0]]["sensitivity"]["prefix"])
    files={k:r["file"] for k,r in load_json(root()/"volumes.json")["pages"].items()}
    parts=limbs()
    by_text=defaultdict(list)
    for r in plan["rows"]:
        if r["phase"]=="down":
            by_text["T"+str(r["form"]+1)].append(r)
    check(set(by_text)==set(ROUTES),"missing phrasing")
    pages={}
    for name,rows in by_text.items():
        check(len(rows)==64,"incomplete paired examples")
        rows.sort(key=lambda r:(r["prefix"] not in clear,r["case_id"]))
        content=render(name,files,[comparison(r,assets,parts,clear) for r in rows],plan["sha256"])
        f=root()/ROUTES[name]
        if not verify:
            with f.open("xb") as fp:
                fp.write(content)
        check(f.read_bytes()==content,"changed diagnostic viewer")
        pages[name]=dict(file=f.name,sha=sha256(f),groups=[r["chain"] for r in rows])
        print("ROUTE_VIEWER",name,len(rows),len(content))
    check(len({k for s in pages.values() for k in s["groups"]})==256, "duplicate entry")
    record(root()/"routes.json",dict(pages=pages,template=sha256(TEMPLATE),method=code("routing","package"),
           diagnostics=sha256(root()/"diagnostics.json")),verify)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--verify",action="store_true")
    run(p.parse_args().verify)
