"""Optional on-server report on one-to-one replays. No publications or network I/O."""
from argparse import ArgumentParser
from html import escape
from pathlib import Path
from statistics import median

from round1.codec import check,sha256
from round3.protocol import load_json
from round7.learn import SEEDS
from .data import root


def rows(tag, cells):
    return "<tr>"+"".join(f"<{tag}>{escape(str(x))}</{tag}>" for x in cells)+"</tr>"


def table(cols, values):
    check(all(len(r)==len(cols) for r in values),"incomplete summary")
    return ('<div class="scroll"><table><thead>'+rows("th",cols)+'</thead><tbody>'+
            "".join(rows("td",r) for r in values)+"</tbody></table></div>")


def summaries(records):
    found=[r for r in records if r["display"]["high"]]
    def same(r):
        a,b=r["before"],r["display"]
        return a["joint"]==b["joint"] and abs(a["frame"]-b["frame"])<=1
    def high(rows,key):
        return sum(r[key]["peak"]>1000 for r in rows)
    def central(rows,fn,n=1):
        return round(median(fn(r) for r in rows),n) if rows else "—"
    counts=[len(records),len(found),high(found,"before"),high(found,"after"),sum(map(same,found))]
    extra=[high(records,"before"),high(records,"after"),
           sum(r["before"]["peak"]<=1000<r["after"]["peak"] for r in records),
           sum(r["before"]["peak"]>1000>=r["after"]["peak"] for r in records)]
    normal=[r for r in records if not r["display"]["high"]]
    stats=[central(found,lambda r:r[k]["peak"]) for k in ("before","after","display")]
    stats.extend([central(found,lambda r:abs(r["after"]["peak"]-r["before"]["peak"])),
                  *[central(group,lambda r:r["before"]["early_min"],3) for group in (found,normal)]])
    return counts, extra, stats


def review_links(focus):
    links=""
    ids={}
    for action,title in (("point_r","右指"),("wave_r","右挥"),("point_l","左指"),("wave_l","左挥")):
        chosen=next((r for r in focus if r["group"] in ("proof","arc") and
                     r["actions"]==[action] and r["frames"]==110),None)
        check(chosen is not None,"missing probe link")
        k=escape(chosen["key"])
        number=k.split("_")[0]
        ids[action]=number
        links+=f'<a href="Round10_Review.html#{k}">{number} · {title} ↗</a>'
    return links,ids["wave_r"]+"、"+ids["point_r"]


def render():
    path=root()
    total=[]
    cohorts=[]
    changes=[]
    digest=[]
    for model in (9,10):
        for seed,label in zip(SEEDS,"AB",strict=True):
            f=path/"probe"/f"{seed}.json"
            raw=load_json(f)
            check(raw["code"]==sha256(Path(__file__).with_name("probe.py")) and
                  raw["onset"]==sha256(path/"onset.json"),"mismatched replay")
            if model==9:
                digest.append(f"<li>种子 {seed} · <code>{sha256(f)}</code></li>")
            data=raw["roles"][f"r{model}_{seed}"]["cases"]
            for key,word in (("wave","挥手"),("point","指向")):
                clips=[v for v in data.values() if v["display"]["action"].startswith(key+"_")]
                check(len(clips)==128,"unpaired diagnostic")
                counts,extra,stats=summaries(clips)
                name=f"R{model} {label} · {word}"
                total.append([name,*counts])
                changes.append([name,*extra])
                if model==10:
                    cohorts.append([name,*stats])
    peaks=sum(a[2] for a in total[4:])
    before=sum(a[3] for a in total[4:])
    aligned=sum(a[5] for a in total[4:])
    lead=(f"R10 实际导出的 512 条额外单侧动作里，有 {peaks} 条出现肩部角速度峰值超过 1,000°/秒。"
          f"同题离线重放时，其中 {before} 条在末步处理前已经超过这一数值。"
          f"{aligned} 条在同一侧肩、前后不超过一帧的位置出现峰值。")
    if peaks and before==peaks:
        lead+=" 应先检查生成段开头的上肢旋转和历史约束如何交接。只调掌面距离无法解释处理前已有的速度峰值。"
    a=table(["模型和动作","条数","导出突变","其中处理前超出","其中处理后超出","同肩且相差 ≤1 帧"],total)
    b=table(["模型和动作","处理前超出","处理后超出","处理后新增","处理后消失"],changes)
    c=table(["R10 组别","处理前","处理后","实际导出","前后绝对差","突变组最小奇异值","其余片段"],cohorts)
    focus=load_json(path/"review/plan.json")["rows"]
    links,guide=review_links(focus)
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>R10 · 肩部突变定位</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f7f6;color:#18383e;font:16px/1.75 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1140px;margin:auto;padding:24px}header,section{background:white;border-radius:13px;padding:22px 28px;margin:0 0 18px}
header{background:#11363d;color:white}h1{font-size:clamp(24px,4vw,36px);line-height:1.35;margin:14px 0}
h2{font-size:20px;margin:0}p{max-width:74ch}small,code{overflow-wrap:anywhere}small{color:#9be7ca}
a{display:inline-block;color:#13353c;text-decoration:none;padding:6px 11px;background:#b7f3de;border-radius:7px;margin:4px 8px 4px 0}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:14px}
th,td{white-space:nowrap;text-align:right;border-bottom:1px solid #d9e5e4;padding:9px}
th{background:#e8f1ef}td:first-child,th:first-child{position:sticky;left:0;background:#edf5f2;text-align:left}
tr:nth-child(even){background:#f7faf9}code{font-size:12px}
@media(max-width:650px){main{padding:10px}section,header{padding:16px}body{font-size:15px}}
</style></head><body><main><header><small>T2M　 /　 R10　 /　 事后诊断</small>
<h1>肩部突然加速，发生在哪一步？</h1><p>"""+lead+"""</p>
<a href="Round10_Report.html">回到总报告</a>"""+links+"""</header>
<section><h2>从最终导出反查同一道题</h2>
<p>每条只取生成段内部相邻帧，不跨历史接缝。用双肩局部旋转的最短角距离乘以 30。先记录显示骨架的峰值，再在相同权重、前缀、提示词和随机种子下重放一次。仅观察，不筛选、不换样本。最后三列仅统计实际导出中出现突变的片段。</p>"""+a+"""</section>
<section><h2>离线重放的末步处理改变了多少条？</h2>
<p>进入最后一步处理前，先读取当前速度积分后的姿态。再观察处理后的同一条结果。包含边界对齐、接触和手部几何在内的末步整体参与比较，未单独隔离某个子模块。每行均覆盖 128 条。</p>"""+b+"""</section>
<section><h2>突变样本的峰值和旋转表示</h2>
<p>前四列数值均取中位数，单位为 °/秒。末两列比较末步处理前双肩前 15 帧的 6D 旋转输入，先求每个 3×2 矩阵的较小奇异值，再取每段最小值和组内中位数。越接近零，两个列向量越难稳定确定正交坐标轴。这里只报告关联。</p>"""+c+"""</section>
<section><h2>复核范围</h2><p>进入 """+guide+""" 号片段，点击肩部峰值按钮，再退一帧。对比该处手腕位移，再用后段曲线检查指向能否保持。原正式分数使用隔离服务导出，离线重放用每批 8 条的即时执行路径，未经过服务的解码平滑。两次执行有数值和后处理差异，不能代替接口实测或宣称因果。1,000°/秒仅作检索标签，不用于选档、训练或机器人限制。</p><ul>"""+ "".join(digest)+"""</ul></section></main></body></html>
"""


def run(verify):
    target=root()/"Round10_Onset.html"
    text=render()
    if not verify:
        with target.open("x",encoding="utf-8") as f:
            f.write(text)
    check(target.read_text(encoding="utf-8")==text,"probe report changed")


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--verify",action="store_true")
    run(parser.parse_args().verify)
