"""Publish static comparison and review links, tied to the selected weights and evidence."""
from argparse import ArgumentParser
from datetime import datetime,timezone,timedelta
from html import escape
import hashlib
from pathlib import Path

from round1.codec import check,sha256
from round3.protocol import load_json,write
from .data import root
from .tables import HEAD,ROLES,build,primary

LABELS={"noise":"短挥手换噪声","words":"改写与单侧","side":"互换时长","clap":"拍手特写","head":"点头与摇头",
        "face":"敬礼、喝水与擦汗","novel":"合掌与举手","chain":"多轮续写","floor":"穿地边缘","basic":"基础动作"}
NAV=["动作对照","变化区间","单侧与噪声","保持与转场","节奏与近脸","表面相交","单流时延","配对时差","末步影响","窗口","开发选型","抽样"]


def esc(x):
    return escape(str(x),quote=True)


def table(d):
    def tr(row,tag):
        return "<tr>"+"".join(f"<{tag}>"+esc(x)+f"</{tag}>" for x in row)+"</tr>"
    css="six" if d["head"]==HEAD else "stats"
    return ('<div class="scroll"><table class="'+css+'"><thead>'+tr(d["head"],"th")+
            '</thead><tbody>'+"".join(tr(x,"td") for x in d["rows"])+"</tbody></table></div>")


def md(d):
    def row(v):
        return "|"+"|".join(str(x).replace("|","\\|") for x in v)+"|"
    return "\n".join(["## "+d["title"],"",d["note"],"",row(d["head"]),row(["---"]+
                     ["---:"]*(len(d["head"])-1)),*[row(r) for r in d["rows"]]])


def graphic(label,denom,values,note):
    bars=[]
    for j,x in enumerate(values):
        fill=100*x/denom
        check(0<=fill<=100,"chart bounds")
        color=["#8da4b2","#5978a5","#07856a"][j//2]
        css="track"+(" gap" if j%2==0 else "")+(" now" if j>=4 else "")
        bars.append(f'<div class="{css}"><span>{HEAD[j+1]}</span><i style="--fill:{fill:.2f}%;--color:{color}"></i><b>{x}</b></div>')
    return (f'<figure class="sheet figure"><div class="row"><h3>{label}</h3><small>通过数 / {denom}</small></div>'
            '<div class="tracks">'+"".join(bars)+'</div><figcaption class="gap">'+esc(note)+'</figcaption></figure>')


def summary(values):
    terms=[]
    def item(title,n,metric,lower=False):
        items=[metric(v) for v in values]
        text=f"{items[4]} · {items[5]}"
        terms.append('<div><b>R9　'+esc(title)+'</b><div class="value">'+text+f'<em>/ {n}</em></div>'+
                     f'<small>R8　{items[2]} · {items[3]}'+("　越低越好" if lower else "　A · B")+'</small></div>')
    item("先挥后起 · 换噪声",128,lambda r:r["groups"]["stability"]["normalized"]["stress"]["chains"])
    item("换时长单侧",80,lambda r:r["groups"]["swap"]["normalized"]["side"])
    item("拍手 · 闭合时相交",20,lambda r:r["surf"]["clap"]["stats"]["cases"],True)
    item("敬礼 · 持续近头时相交",32,lambda r:r["surf"]["salute"]["stats"]["cases"],True)
    return "".join(terms)


def heat(values):
    names=['<th>模型</th>']+[f"<th>{i+1:02}</th>" for i in range(16)]
    lines=[]
    for name,obj in zip(HEAD[1:],values):
        z=obj["groups"]["stability"]["normalized"]["stress"]
        check(len(z["per_seed"])==16 and sum(z["per_seed"])==z["chains"],"noise bins")
        data=[]
        for i,v in enumerate(z["per_seed"]):
            color="#fff" if v>=5 else "#153e40"
            bg="#fbdfcc" if not v else f"rgba(7,106,88,{.105*v+.07:.3f})"
            data.append(f'<td style="color:{color};background:{bg}" title="{name} · {125021+10*i}">{v}</td>')
        lines.append("<tr><td>"+name+"</td>"+"".join(data)+"</tr>")
    return "<table><thead><tr>"+"".join(names)+"</tr></thead><tbody>"+"".join(lines)+"</tbody></table>"


def render(tables,values,review,rows,notes,stamp):
    def visits():
        for key,label in LABELS.items():
            hits=[r for r in rows if r["group"]==key]
            if key=="face":
                hits.sort(key=lambda x:x["actions"]!=["salute"])
            check(len(hits)>0,"missing panel "+key)
            yield '<a href="Round9_Review.html#'+esc(hits[0]["key"])+'">'+label+' · '+str(len(hits))+'</a>'
    sections=[]
    menu=[]
    check(len(tables)==len(NAV),"missing report section")
    for i,(caption,d) in enumerate(zip(NAV,tables),1):
        sections.append(f'<section class="sheet" id="t{i}"><div class="section-title"><span class="tag">{i:02}'
                   '</span><h2>'+esc(d["title"])+'</h2></div><p class="explain">'+esc(d["note"])+'</p>'+table(d)+'</section>')
        menu.append(f'<a href="#t{i}">{caption}</a>')
    fields=[primary(v) for v in values]
    charts=graphic("额外单侧动作",256,[v["额外单侧 / 256"] for v in fields],
        "左右挥手和指向，横跨两种措辞、两个长度和两个随机种子。")
    charts+=graphic("实际显示骨架上的敬礼",32,[v["敬礼 · 显示 / 32"] for v in fields],
        "只计算右腕接近头部、保持地坐且接缝连续的样本。接触与手型还需看片。")
    template=Path(__file__).with_suffix(".html")
    data=dict(LEAD=esc(notes["lead"]),VERDICT=esc(notes["verdict"]),SUMMARY=summary(values),BARS=charts,
              FILMS=review["n"],ZOOM=review["closeups"],LINKS="".join(visits()),HEAT=heat(values),
              CAUTIONS="".join("<p>"+esc(t)+"</p>" for t in notes["cautions"]),
              MENU='<a href="#noise">噪声分布</a>'+"".join(menu)+'<a href="#how">复核说明</a>',
              TABLES="".join(sections),LOCK=sha256(root()/"selection.json"),DATE=esc(stamp))
    html=template.read_text(encoding="utf-8")
    for k,v in data.items():
        check("@@"+k+"@@" in html,"tag "+k)
        html=html.replace("@@"+k+"@@",str(v))
    check("@@" not in html,"unfilled report tag")
    return html


def run(verify):
    p=root()
    record=p/"report.json"
    review=load_json(p/"review/package.json")
    check(sha256(p/"review/manifest.json")==review["input"] and all(
          sha256(p/k)==v for k,v in review["pages"].items()),"review package changed")
    films=load_json(p/"review/manifest.json")["clips"]
    tables,values=build()
    notes=dict(verdict="待复核",lead="同一套输入对比两组 R9 与 R8、R6。结果按 A、B 顺序列出。",
               cautions=["请优先核对短挥手往返、手掌间隙、敬礼、指向和边界。自动成绩不等同于人工验收。"])
    v=p/"decision.json"
    if v.exists():
        notes=load_json(v)
        for k in ("comparison","performance","selection"):
            check(notes[k]==sha256(p/(k+".json")),"stale editorial verdict")
    timestamp=load_json(record)["date"] if verify else datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
    text=render(tables,values,review,films,notes,timestamp)
    plain="# Motion Lab 09 · 同题实测明细\n\n"+"\n\n".join(md(d) for d in tables)+"\n"
    files={"Round9_Report.html":text,"evidence.md":plain}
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
