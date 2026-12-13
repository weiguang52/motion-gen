"""Publish static comparison and review links, tied to the selected weights and evidence."""
from argparse import ArgumentParser
from datetime import datetime,timezone,timedelta
from html import escape
import hashlib
from pathlib import Path

from round1.codec import check,sha256
from round3.protocol import load_json,write
from .data import root
from round8.stability import SAMPLES
from .tables import HEAD, ROLES, build

def esc(x):
    return escape(str(x),quote=True)


def table(d):
    def tr(row,tag):
        return "<tr>"+"".join(f"<{tag}>"+esc(x)+f"</{tag}>" for x in row)+"</tr>"
    css="eight" if d["head"]==HEAD else "stats"
    return ('<div class="scroll"><table class="'+css+'"><thead>'+tr(d["head"],"th")+
            '</thead><tbody>'+"".join(tr(x,"td") for x in d["rows"])+"</tbody></table></div>")


def md(d):
    def row(v):
        return "|"+"|".join(str(x).replace("|","\\|") for x in v)+"|"
    return "\n".join(["## "+d["title"],"",d["note"],"",row(d["head"]),row(["---"]+
                     ["---:"]*(len(d["head"])-1)),*[row(r) for r in d["rows"]]])



def fronts(d):
    report=d["groups"]
    c=d["obs"]["crossed"]
    waves,points=c["wave"],c["point"]
    stress=report["stability"]["normalized"]["stress"]
    novel=report["novel"]["native"]
    return [waves["score"],waves["full"],points["score"],points["single"],
            points["repeated"],stress["chains"],novel["by_action"]["salute"]["passed"],
            report["turns"]["normalized"]["chains"]["ok"]]


def cards(values):
    labels=[("挥手通过",128),("完整横摆",128),("指向通过",128),("单次稳持",128),
            ("重复指向风险 ↓",128),("短挥后起整链",128),("敬礼 · 显示",32),("多轮整链",48)]
    hints=["额外题 · 沿用原评分","额外题 · 腕部轨迹","额外题 · 沿用原评分","额外题 · 腕部轨迹",
           "越少越好，须看片","2.5 秒挥手再起立","按实际显示骨长复算","48 条完整续写"]
    rows=[fronts(d) for d in values]
    out=[]
    for col,(label,n) in enumerate(labels):
        fields=[]
        for i,name in enumerate(("R6","R8","R9","R10")):
            a,b=[row[col] for row in rows[2*i:2*i+2]]
            bars="".join(f'<i style="width:{q*100/n:.3f}%"></i>' for q in (a,b))
            fields.append(f'<div class="line"><span>{name}</span><div class="bars">{bars}</div><b>{a} · {b}</b></div>')
        out.append('<article class="card'+(' warn' if col==4 else '')+'">'+
             f'<h3>{esc(label)} <small>/ {n}</small></h3><p>{esc(hints[col])}</p>'+''.join(fields)+'</article>')
    return "".join(out)


def heat(values):
    rows=[]
    for title,d in zip(HEAD[1:],values,strict=True):
        stats=d["groups"]["stability"]["normalized"]["stress"]
        counts=stats["per_seed"]
        check(len(counts)==len(SAMPLES)==16 and sum(counts)==stats["chains"],"wrong stress roster")
        cells="".join(f'<td class="v{v}">{v}</td>' for v in counts)
        rows.append(f'<tr><th>{title}</th>{cells}<td>{sum(counts)}</td></tr>')
    head="".join(f'<th>{n}</th>' for n in SAMPLES)
    return ('<div class="scroll"><table class="heat"><thead><tr><th>版本</th>'+head+
            '<th>整链</th></tr></thead><tbody>'+"".join(rows)+'</tbody></table></div>')


def links(rows):
    def group(group):
        return lambda r:r["group"]==group
    def tag(action):
        return lambda r:r["actions"]==[action]
    selectors=[
        ("01","短挥手换噪声",lambda r:r["group"]=="noise" and r["seeds"][0]==125041),
        ("02","3 秒左挥",lambda r:r["group"]=="arc" and r["actions"]==["wave_l"] and r["frames"]==110 and r["why"]=="fragile"),("03","指住后回撤",lambda r:r["group"]=="proof" and r["why"]=="again"),
        ("04","单次伸展",group("proof")),("05","拍手",tag("clap")),
        ("06","敬礼",lambda r:r["actions"]==["salute"] and any(not all(v["display"]) for v in r["reports"][-2:])),("07","续写与站姿",lambda r:r["group"]=="chain" and any(not all(v["passed"]) for v in r["reports"][-2:])),("08","抬高不足 · 斜指",tag("diagonal")),("09","近地风险",group("floor")),
        ("10","起手突变",lambda r:r["group"]=="arc" and r["actions"]==["wave_r"] and r["frames"]==110)]
    chosen=set()
    links=[]
    for _,name,rule in selectors:
        hit=next((r for r in rows if rule(r) and r["key"] not in chosen),None)
        if hit:
            chosen.add(hit["key"])
            key=esc(hit["key"])
            links.append(f'<a href="Round10_Review.html#{key}"><b>{key.split("_")[0]}</b>{name} ↗</a>')
    return "".join(links)


def checks(values):
    tr=[]
    def row(label,target,x,fn):
        a,b=x
        state="满足" if all(fn(v) for v in x) else "复核"
        if not fn(a) or not fn(b):
            state="未达"
        tr.append(f'<tr><th>{esc(label)}</th><td>{esc(target)}</td><td>{esc(a)}</td><td>{esc(b)}</td>'+
                  f'<td class="{"good" if state=="满足" else "bad"}">{state}</td></tr>')
    def test(label,target,fn):
        row(label,target,[fn(d) for d in values[-2:]],lambda x:x==target)
    test("无前缀逐元素一致",160,lambda d:d["bypass"]["equal"])
    test("无前缀语义",110,lambda d:d["bypass"]["semantic"])
    for k,l,n in (("hold","地坐静止",200),("rise","完整起立",200),("seams","接缝",600)):
        def get(d):
            def item(t):
                z=d["groups"][t]["normalized"]
                return z[k] if k=="seams" else z[k]["passed"]
            return str(item("primary"))+" / "+str(item("swap"))
        test(l,str(n)+" / "+str(n),get)
    test("多轮异常朝向 / 48",0,lambda v:v["groups"]["turns"]["absolute"]["over90"])
    test("压力异常朝向 / 128",0,lambda v:v["groups"]["stability"]["normalized"]["stress"]["yaw90"])
    test("足底深穿 / 81,000 帧","0 / 0",lambda v:" / ".join(str(v["groups"][t]["mesh"]["feet5"]) for t in ("primary","swap")))
    test("拍手相交 / 20",0,lambda v:v["surf"]["clap"]["stats"]["any_hit"])
    test("敬礼相交 / 32",0,lambda v:v["surf"]["salute"]["stats"]["any_hit"])
    perf=load_json(root()/"performance.json")
    for trial,title in (("first","首轮"),("repeat","重启")):
        for part,name,lo,hi in (("hot","热",330,340),("cold","冷",400,410)):
            ms=[perf["runs"][t.split("_")[1]]["stats"][t][trial]["0_"+part]["latency_ms"][0] for t in ROLES[-2:]]
            row(title+" · "+name+" P50 ms",f"{lo}–{hi}",[f"{v:.2f}" for v in ms],lambda x:lo<=float(x)<=hi)
    return ('<div class="scroll"><table class="check"><thead><tr><th>检查</th><th>目标</th><th>R10 A</th><th>R10 B</th><th>结果</th></tr></thead><tbody>'+
            "".join(tr)+'</tbody></table></div>')


def render(tables,values,review,rows,notes,stamp):
    p=root()
    spec=load_json(p/"selection.json")
    toc=[]
    sections=[]
    for n,d in enumerate(tables,1):
        label=esc(d["title"])
        toc.append(f'<a href="#table{n}">{n:02}　{label}</a>')
        sections.append(f'<details id="table{n}"'+(' open' if n==1 else '')+
            f'><summary><span>{n:02}</span>{label}</summary><p>{esc(d["note"])}</p>'+table(d)+'</details>')
    info=load_json(p/"exposure.json")
    check(sum(v["examples"] for v in info["records"].values())==218240,"exposure changed")
    flags=notes["cautions"]
    body="".join(f"<li>{esc(s)}</li>" for s in flags)
    fields=dict(DATE=esc(stamp),BOARD=cards(values),HEAT=heat(values),INDEX="".join(toc),DATA="".join(sections),
              N=review["n"],IMAGES=review["images"],CLOSE=review["closeups"],K=len(review["preview"]),
              LINKS=links(rows),NOTES=body,CONTENT=esc(notes["lead"]),STATUS=esc(notes["verdict"]),
              SAFETY=checks(values),SELECT=esc(spec["stage"]),SHA=sha256(p/"selection.json"),
              DELTAS="".join(f'<p>{esc(k)}　<code>{esc(v)}</code></p>' for k,v in spec["models"].items()))
    html=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    for k,v in fields.items():
        check("@@"+k+"@@" in html,"missing marker "+k)
        html=html.replace("@@"+k+"@@",str(v))
    check("@@" not in html,"incomplete report")
    return html


def run(verify):
    p=root()
    record=p/"report.json"
    review=load_json(p/"review/package.json")
    check(sha256(p/"review/manifest.json")==review["input"] and all(
          sha256(p/k)==v for k,v in review["pages"].items()),"review package changed")
    films=load_json(p/"review/manifest.json")["clips"]
    tables,values=build()
    notes=dict(verdict="待复核",lead="同一套输入对比 R10、R9、R8 与 R6。结果按 A、B 顺序列出。",
               cautions=["请优先核对短挥手往返、手掌间隙、敬礼、指向和边界。自动成绩不等同于人工验收。"])
    v=p/"decision.json"
    if v.exists():
        notes=load_json(v)
        for k in ("comparison","performance","selection","observations"):
            check(notes[k]==sha256(p/(k+".json")),"stale editorial verdict")
    timestamp=load_json(record)["date"] if verify else datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    text=render(tables,values,review,films,notes,timestamp)
    plain="# Motion Lab 10 · 同题实测明细\n\n"+notes["lead"]+"\n\n"+"\n\n".join(md(d) for d in tables)+"\n"
    files={"Round10_Report.html":text,"evidence.md":plain}
    hashes={k:hashlib.sha256(value.encode()).hexdigest() for k,value in files.items()}
    source=Path(__file__)
    index=dict(date=timestamp,pages=hashes,n=len(tables),code=sha256(source),
               template=sha256(source.with_suffix(".html")),tables=sha256(source.with_name("tables.py")),
               manifest=review["input"],decision=sha256(v) if v.exists() else None)
    if verify:
        check(load_json(record)==index,"report content changed")
    else:
        check(not record.exists() and not any((p/f).exists() for f in files),"report already exists")
        for k,value in files.items():
            with (p/k).open("x",encoding="utf-8") as out:out.write(value)
        write(record,index)
    check(all(sha256(p/k)==h for k,h in hashes.items()),"report checksum")
    print("REPORT_OK",timestamp,len(tables),hashes,flush=True)


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("--verify",action="store_true")
    run(a.parse_args().verify)
