"""Static, standalone 30 Hz HTML volumes. No web server, CDN, model or prior page is needed."""
import argparse
import base64
from collections import Counter
import json
from pathlib import Path

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json
from .tracks import ORDER
from .movies import families, read, shorts, parse, bounds, STAGES
from .paths import root, record, code
from .plan import load, RUBRIC, OOD, SIT, CN

TEMPLATE = Path(__file__).with_name("viewer.html")
SHORT = ["sits down on the floor", "sits on the floor", "sits down … remains seated", "lowers … to a seated position"]
INTRO = {
    "W":"固定模型、历史、时长与各轮采样种子，只换第一句。逐格看髋部下降、双脚和掌指，再看表达阶段身体是否仍在地面。",
    "C":"看三次接缝，核对下降是否从站姿开始、动作是否确实发生在地坐段、起立是否有地坐起点。前一段失败后仍然使用实际输出。",
    "U":"先看左右和动作幅度，再看肩部起势与脚底。点按下方数值可定位到对应画格。",
    "M":"三段连续输入，第二、三段均无姿态补词。检查是否保留站姿、上一段是否停止，以及下一段是否真正开始。"
}


def focus(roles):
    # Balanced descriptive examples plus explicitly selected hard cases. Never a scoring subset.
    singles = [f"U{(i*7)%16+1:02d}_{i:02d}_{i%2}" for i in range(22)]
    multi = [f"M{i*2+1:02d}_{i}" for i in range(8)]
    cycles = [f"C{i+1:02d}_{(i//4)%2}_{(i//8)%2}_{i%4}" for i in range(16)]
    peaks = []
    for name in ORDER[:2]:
        rows = list(roles[name]["rows"].values())
        for condition, metric in (
            (lambda v:True,lambda v:max(v["peak"],v["join"])),
            (lambda v:v["phase"]=="up" and v["entry"], lambda v:v["peak"]),
            (lambda v:not v["safe"], lambda v:v["seam_dps"]),
            (lambda v:True,lambda v:v["yaw"]),
            (lambda v:v["phase"]=="down",lambda v:-v["contact"]["feet_m"])):
            candidates = [r for r in rows if condition(r)]
            if candidates:
                peaks.append(max(candidates, key=lambda r:(metric(r),r["id"]))["chain"])
    return list(dict.fromkeys([shorts()[0], *singles[:2], multi[0], cycles[0], *shorts()[1:],
                               *singles[2:], *multi[1:], *cycles[1:], *peaks]))


def status(r):
    if not r["entry"]:
        return "入口不符"
    if r["task"] is None:
        return ("姿态通过" if r["structure"] else "结构未过")+" · 待审"
    if r["task"]:
        return "指令通过"
    if not r["posture"]:
        return "姿态未过"
    if r["phase"] in ("down","up"):
        return "转场未过"
    return "侧别冲突" if r["side_conflict"] else "表达或接缝未过"


def snapshot(r, turn, first):
    m = r["contact"]
    w = r["warning"]
    y = abs((turn[first:first+r["n"]]-turn[first-1]+180)%360-180)
    check(len(y)==r["n"] and abs(y.max()-r["yaw"]) < .105, "yaw projection")
    peak = max(r["peak"], r["join"])
    return dict(task=r["task"], label=status(r), seam=not w["seam"],
                peak=round(peak,2), frame=r["peak_frame"] if peak==r["peak"] else 0,
                arm=w["shoulder_any"], feet=w["feet"], hands=w["hands"],
                foot=round(m["feet_m"]*100,4), hand=round(m["hands_m"]*100,4),
                fidx=m["feet_at"], hidx=m["hands_at"], yaw=round(r["yaw"],3),
                turn=w["turn"], yidx=int(y.argmax()))


def payload(key, roles, histories):
    raw, rows, names, hashes = read(key)
    n = raw.shape[1]
    p, lows, _, heading, speed, _, _ = parse(raw)
    pid = rows[0]["prefix"]
    kind = key[0]
    special = kind=="W"
    cuts = np.cumsum([20]+[r["n"] for r in rows])[:-1].tolist()
    parts, panels, risks = [], [], set()
    for r in rows:
        k = r["action"]
        parts.append(dict(n=r["n"], stage=STAGES[r["phase"]], cn=CN[k],
                          rubric=RUBRIC.get(k), text=r["text"]))
    for i,name in enumerate(names):
        role = ORDER[int(key[1])] if special else ORDER[i]
        family = "C"+key[3:]+"_"+str(i) if special else key
        stats = []
        for j,row in enumerate(families()[family]):
            case = roles[role]["rows"][row["case_id"]]
            t = cuts[j]
            v = snapshot(case, heading[i], t)
            check(abs(speed[i, t+v["frame"]]-v["peak"]) < .061 and
                  abs(lows[i, t+v["fidx"],1]*100.-v["foot"]) < .009 and
                  abs(lows[i, t+v["hidx"],0]*100.-v["hand"]) < .009, "video vs geometry")
            if not v["seam"]:
                risks.add("seam")
            if v["arm"]:
                risks.add("shoulder")
            if v["feet"] or v["hands"]:
                risks.add("depth")
            if v["turn"]:
                risks.add("turn")
            stats.append(v)
        if roles[role]["chains"][family]["direction"]:
            risks.add("turn")
        panels.append(dict(label=" ".join(name.split()),
                           instruction=SIT[i] if special else None, stats=stats))
    label = " → ".join(z["cn"] for z in parts)
    if not special and kind=="C":
        label += " · T"+str(rows[0]["form"]+1)
    if special:
        label="T1–T4 · "+parts[1]["cn"]+" · "+("A" if key[1]=="0" else "B")
    untrained = any(t["action"] in OOD for t in rows)
    text = " ".join([key,pid,label,*[t["text"] for t in parts],*(SIT if special else [])])
    note = INTRO[kind]
    if untrained:
        note += " 本组含未微调表达，请按下列可见动作标准人工复核。"
    return dict(id=key, kind=kind, frames=n, box=bounds(p,lows), prefix=pid, title=label, search=text,
                note=note, cuts=cuts, parts=parts, panels=panels, risks=sorted(risks), ood=untrained,
                inputs=hashes, motion="末段手腕平缓" if histories[pid]["activity"]=="calm" else "末段手腕活动",
                bin=base64.b64encode(raw.tobytes()).decode("ascii"))


ROUTES = {f"T{i}":("Round12_Routing.html" if i==4 else f"Round12_Routing_T{i}.html") for i in range(1,5)}


def render(volume, files, cases, digest):
    context = ("重点页按任务覆盖选例并追加极值与问题片段，不可据此估计总体通过率。"
               if volume=="重点" else "这一卷收录该站姿来源的完整测试。")
    if volume in ROUTES:
        context = "每卷 64 对同句诊断。横向比较路由，纵向比较两份权重，使用原始返回的全部历史与原高度。"
    data = dict(plan=digest, volume=volume, files={**ROUTES,**files}, cases=cases, context=context, sit=SIT, short=SHORT)
    source = TEMPLATE.read_text(encoding="utf-8")
    title = "重点对照" if volume=="重点" else "站姿分卷 "+volume
    if volume in ROUTES:
        title = "同句切换路由 "+volume
    raw = json.dumps(data, separators=(",",":"), allow_nan=False, ensure_ascii=False).replace("<",r"\u003c")
    check(source.count("%%DATA%%")==1 and "%%TITLE%%" in source, "template contract")
    return source.replace("%%TITLE%%", title).replace("%%DATA%%", raw).encode("utf-8")


def run(verify=False):
    plan = load()
    evidence = load_json(root()/"summary.json")
    check(evidence["records"] == sha256(root()/"ledger.json") and evidence["plan"]==plan["sha256"] and
          evidence["method"]==code("ledger"), "ledger drift")
    roles = load_json(root()/"ledger.json")
    rows = load_json(root()/"histories.json")["rows"]
    histories = {r["prefix"]:r for r in rows}
    shelves = {"重点":focus(roles)}
    files = {"重点":"Round12_Review.html"}
    for pid in histories:
        keys = [k for k,v in families().items() if v[0]["prefix"]==pid]
        check(Counter(k[0] for k in keys)==dict(U=44,M=8,C=16), "partial volume")
        shelves[pid]=keys
        files[pid]="Round12_"+pid+".html"
    seen = set()
    book = {}
    for volume, keys in shelves.items():
        playlist = [payload(key,roles,histories) for key in keys]
        seen.update(keys)
        target = root()/files[volume]
        output = render(volume,files,playlist,plan["sha256"])
        if not verify:
            with target.open("xb") as f:
                f.write(output)
        check(target.read_bytes()==output, "changed volume")
        book[volume] = dict(file=files[volume], sha=sha256(target), size=len(output), groups=keys,
                            frames=sum(r["frames"] for r in playlist))
        print("VOLUME", volume, len(keys), len(output), flush=True)
    check(seen == set(families())|set(shorts()) and len(book)==17, "uncatalogued motion")
    record(root()/"volumes.json", dict(pages=book, template=sha256(TEMPLATE), method=code("package"),
           data=sha256(root()/"summary.json")), verify)
    print("CATALOG_OK", len(seen), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    run(p.parse_args().verify)
