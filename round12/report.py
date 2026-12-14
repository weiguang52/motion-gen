"""Build the reading view and the detailed tables from the same signed-off measurements."""
import argparse
from html import escape
from pathlib import Path

from round1.codec import check, sha256
from round3.protocol import load_json
from .paths import root, code, record
from .plan import CN, SIT, COMMON, OOD
from .tracks import ORDER

LABELS = dict(zip(ORDER, ("R11 A","R11 B","R6 A","R6 B")))
STAGES = dict(single="站姿单轮",multi="站姿多轮",down="坐到地面",seated="地坐表达",up="起立",all="全部")
TEMPLATE = Path(__file__).with_name("report.html")


def ratio(v):
    return str(v[0])+"/"+str(v[1]) if v[1] else "—"


def number(x):
    return f"{x:.1f}"


def pair(x):
    return " / ".join(number(a) for a in x)


def tables(d, b):
    v = d["roles"]
    details = b["details"]
    def block(key, title, text):
        chapters.append(dict(id=key, title=title, text=text, tables=[]))
    def table(title, fields, rows, note=""):
        data = [[str(t) for t in r] for r in rows]
        names = fields.split()
        check(data and all(len(r)==len(names) for r in data), "incomplete "+title)
        chapters[-1]["tables"].append(dict(title=title,columns=names,rows=data,note=note))
    chapters = []
    block("core","核心比较","同题、同历史、同采样种子。A 和 B 是两份训练权重。每行 1,856 次正式续写，分别来自 704 个单轮、128 条站姿三轮、256 条站坐动起链。下表只对具有动作判据的指令计语义分。")
    table("动作、顺序与物理条件","模型 站姿单轮 三段全对 完整下降 地坐表达 完整起立 三阶段全对 加入全部硬指标后",
        ([LABELS[k],ratio(s["single"]["task"]),ratio(s["chains"]["multi"]["task"]),ratio(s["down"]["task"]),
          ratio(s["seated"]["task"]),ratio(s["up"]["task"]),ratio(s["chains"]["cycle"]["task"]),
          ratio(s["chains"]["cycle"]["clean"])] for k in ORDER for s in [v[k]]),
        "三段全对要求站着连续完成三条常见指令。闭环最后两列限常见表达，分母包含起点失败的链。物理条件同时检查接缝、左右肩、足底、掌指及分段与整链朝向。")
    table("全部任务的姿态与接缝","模型 单轮结构 三轮结构 三轮无风险 下降末段地坐 地坐表达入口 具备起立入口 最后站稳 闭环结构 闭环无风险",
        ([LABELS[k],s["single"]["structure"],m["pose"],m["technical"],s["down"]["low"],s["seated"]["entry"],
          s["up"]["entry"],s["up"]["high"],c["pose"],c["technical"]]
         for k in ORDER for s in [v[k]] for m,c in [(s["chains"]["multi"],s["chains"]["cycle"])]),
        "单轮共 704 条，三轮共 128 链，闭环及其中的各阶段共 256 条。结构仅核对入口、姿态、转场顺序及接缝，未微调表达的可辨识性单独人工评定。")
    contrasts = {"single":"站姿单轮","multi_chain":"站姿三轮全对","down":"完整下降",
                 "seated":"地坐表达","up":"完整起立","cycle_chain":"三阶段全对"}
    table("R11 相对 R6 的配对差异","种子 任务 分母 仅R11通过 仅R6通过 差值百分点 来源重采样95%区间",
        ([seed, label, x["n"],x["gain"],x["loss"],x["points"]," 至 ".join(map(str,x["interval"]))]
         for seed in ("A","B") for key,label in contrasts.items() for x in [d["paired"][seed][key]]),
        "按 16 份来源有放回配对抽样 5,000 次，保留同源的所有时长和说法。该区间用于描述这批来源，未计入预训练语料不确定性和更多训练种子。")
    block("wording","下降说法","四个说法对每个模型均有 64 次。16 条站姿，各用两种生成时长和两枚采样种子。闭环后两段固定，保留各自的实际历史。")
    table("四种自然语言输入","编号 真实输入",(("T"+str(i+1),t) for i,t in enumerate(SIT)))
    table("从站姿到地坐，按说法拆解","模型 说法 路由 末段地坐 完整下降 3秒 6秒 足底深穿 掌指深穿 闭环结构",
        ([LABELS[k],"T"+str(i+1),{0:"通用",1:"表达",2:"静止",3:"切换"}[z["intent"]],s["low"],s["task"][0],
          z["hits_3s"],z["hits_6s"],s["warning"]["feet"],s["warning"]["hands"],x["chain"]["pose"]]
         for k in ORDER for i in range(4) for x in [v[k]["forms"][str(i)]] for s in [x["down"]]
         for z in [details[k]["path"][str(i)]]),
        "每个时长各 32 条。下降还须从站姿出发，连续通过中间高度、骨盆累计下降超过 38 cm、单帧高度差小于 10.5 cm 且坐稳。")
    table("入口与终点分开","模型 起立入口 样本 最后站立 完整起立 肩速超线",
        ([LABELS[k],label,x["n"],x["end"],x["task"],x["peak"]]
         for k in ORDER for key,label in (("good_history","有效地坐"),("bad_history","不满足地坐"))
         for x in [v[k][key]]),
        "只发出起立请求无法证明此前坐稳。入口不符合的仍计入完整链和全部风险的分母。")
    block("contact","接缝与支撑","所有阶段都保留失败片段，按调用计数。按返回的 30 fps 局部旋转测左右肩的最大角速度。整段包含边界，前 24 帧只测其内部 23 次增量。")
    table("分阶段硬指标","模型 阶段 条数 接缝通过 边界超线 起势超线 后段超线 整段超线 肩峰 足底深穿 掌指深穿 偏转>90°",
        ([LABELS[k],label,r["n"],r["n"]-w["seam"],extra["exceed_join"],w["onset"],extra["later"],
          w["shoulder_any"],number(max(q["join"][-1],q["peak"][-1])),w["feet"],w["hands"],w["turn"]]
         for k in ORDER for stage,label in STAGES.items() if stage!="all" for r in [v[k][stage]]
         for extra in [details[k]["actual"][stage]] for q,w in [(r["quantiles"],r["warning"])]),
        "肩速诊断线为 >1,000°/s。接缝另查前三次跨帧的全部关节角速 ≤720°/s、首帧最大关节位移 ≤16 cm、根位移 ≤8.5 cm。分段偏转以各段输入的最后朝向为基准。")
    table("整链朝向与肩速最大值","模型 站姿三轮偏转>90° 闭环偏转>90° 接缝失败数 接缝最大位移cm 骨盆最大步长cm 最快片段 肩峰°/s",
        ([LABELS[k],s["chains"]["multi"]["turn"],s["chains"]["cycle"]["turn"],
          len(details[k]["bad_join"]),number(q["joint_m"][-1]*100),number(q["root_m"][-1]*100),
          p["id"]+" · "+str(p["frame"]+1),number(p["deg_s"])]
         for k in ORDER for s in [v[k]] for q in [s["all"]["quantiles"]] for p in [details[k]["worst"]]),
        "整链相对首段历史的最后一帧计算。最快片段的末位为段号，后缀是该段生成帧的一基编号。位移为历史与新段边界值。")
    table("全表面复核","模型 阶段 部位 深穿条数 历史末帧已深穿 第7帧起仍有 末15帧出现 深穿帧数 最低cm",
        ([LABELS[k],STAGES[phase],label,m["clips"],m["inherited"],m["late"],a["last_"+end],
          m["frames"],m["min_cm"]] for k in ORDER for phase in ("single","multi","down","seated","up")
         for col,label,end in (("feet","足底","foot"),("hands","掌指","hand"))
         for m in [v[k][phase]["contact"][col]] for a in [details[k]["actual"][phase]]),
        "用 24,256 个模板顶点独立蒙皮，按足部 2,892 点和手部 4,598 点的最低高度小于 −5 cm 计深穿。保留输入历史的世界高度。第 7 帧以后和末 15 帧两列都按片段去重。")
    table("补充检查，输入历史全程手脚无深穿","模型 来源数 完整下降 下降且无风险 足底深穿 掌指深穿 切换路由数 其中手脚均深穿",
        ([LABELS[k],len(z["prefix"]),ratio(z["full"]),ratio(z["clean"]),z["foot"],z["hand"],
          z["switched"],z["both"]] for k in ORDER for z in [details[k]["sensitivity"]]),
        "16 组真实历史中，有 10 组映射到展示模板时足底已低于 −5 cm。另看全程未深穿的 6 组仍可复现问题。此为事后分层，主表保留全部来源。")
    block("semantics","动作语义","常见动作沿用原几何判据，要求在目标姿态内发生，左右互斥。未微调动作没有可靠自动语义评分。高度、手腕位移或自然度单项均不能代表表达正确。")
    table("站姿单轮的常见指令","动作 R11·A R11·B R6·A R6·B",
        ([CN[act]]+[ratio(v[k]["actions"][act]["task"]) for k in ORDER] for act in COMMON),
        "每个动作 16 个来源，分别测 3 秒和 6 秒。单侧方向判错和双侧同时触发均不计分。")
    table("未微调的单轮表达，仅列入口与姿态结构","动作 R11·A R11·B R6·A R6·B",
        ([CN[act]]+[str(v[k]["actions"][act]["structure"])+"/32" for k in ORDER] for act in OOD),
        "以微调清单及 R11 预留词表为准，不能排除预训练见过。咳嗽、睡觉等低头动作可能触发严格站立判据，未放宽标准。")
    table("按每次生成时长分开","模型 阶段 生成秒数 结构 指令 指令且无硬风险 肩速超线",
        ([LABELS[k],STAGES[g],s,str(r["structure"])+"/"+str(r["n"]),ratio(r["task"]),ratio(r["clean"]),
          r["warning"]["shoulder_any"]] for k in ORDER for g in ("single","multi","down","seated","up")
         for s in ("3","6") for r in [v[k][g]["seconds"][s]]),
        "每段按实际时长归组，同一链的时长可以不同。地坐表达按全部常见请求计分，包括此前下降未能完成的样本。")
    block("intervention","机制定位","隔离重放全部下降，保留英文、真实历史、长度和采样种子，交替顺序只替换意图 ID。派生的站姿支撑、上肢置信度和噪声处理仍按模型自身逻辑联动。原路由重放与正式输出逐元素一致才纳入。诊断不进入主表。")
    table("固定条件切换路由","权重 路由 坐稳 完整下降 解码前深穿 最终深穿 第7帧后深穿 加入硬指标后 取消历史锚定根跳>8.5cm",
        ([LABELS[k],label,r["seated"],r["task"],r["pre"]["unsafe"],r["post"]["unsafe"],
          r["post"]["late"],z["clean"],z["noisy_if_shifted"]]
         for k in ORDER[:2] for arm,label in (("express","表达"),("change","切换"))
         for r in [d["diagnosis"][k][arm+"_all"]] for z in [b["mechanism"][k][arm]]),
        "各行 256 条。深穿为手或脚任一部位触线。根跳列只按同一条样本的原始平移量回算，不实际移动角色或修改视频。")
    table("同一句话切换路由后的完整下降","模型 说法 全走表达 全走切换 切换后手或足深穿",
        ([LABELS[k],"T"+str(i),s["express_T"+str(i)]["task"],s["change_T"+str(i)]["task"],
          s["change_T"+str(i)]["post"]["unsafe"]] for k in ORDER[:2] for i in range(1,5)
         for s in [d["diagnosis"][k]]),
        "每行各 64 次。表达路由固定根与腿。切换可松开站姿，但当前接触修正依赖从地坐出发的标记。切换不能同时解决下降和触地问题。")
    table("相同采样种子下 A 与 B 的坐标差","版本 站姿单轮 站姿三轮 下降 地坐表达 起立",
        ([version.upper()]+[f"{x[g][0]:.3f} / {x[g][-1]:.3f}" for g in list(STAGES)[:-1]]
         for version,x in b["drift_mm"].items()),
        "每个片段先取全部关节各轴坐标差绝对值的最大值，再报片段中位数 / 最大值，单位 mm。")
    block("timing","单流时延","4090、FP32、CFG 5、每次 16 次 CUDA Graph 回放。在独立 loopback 服务从 POST 发起计到收到完整 NPY，每个进程先预热 6 次，再测相同历史、文本和种子的 80 对未命中与命中文本编码请求。禁用整条响应缓存。")
    bench = [(k,"首轮",d["timing"][k]) for k in ORDER]+[(k,"重启",d["restart"][k]["after"]) for k in ORDER[:2]]
    table("端到端耗时，毫秒 P50 / P95","版本 轮次 启动秒 热文本 未命中 3秒热 6秒热 3秒未命中 6秒未命中",
        ([LABELS[k],stage,number(t["boot_s"]),*[pair(t["stats"][col]) for col in
         ("0_hot","0_cold","90_hot","180_hot","90_cold","180_cold")]] for k,stage,t in bench),
        "按长度各 40 对，总体 80 对。进程启动耗时另列，未命中只指编码缓存。重启后 80 个动作哈希复现数分别为 "+
        "、".join(LABELS[k]+" "+str(d["restart"][k]["equal"]) for k in ORDER[:2])+"。")
    return chapters

def report(d, b, volumes):
    content = tables(d,b)
    check(len(volumes["pages"])==21, "missing viewers")
    v = d["roles"]
    def both(get):
        return " / ".join(str(get(v[k])) for k in ORDER[:2])
    facts = [
        ("站姿三段全对",both(lambda s:s["chains"]["multi"]["task"][0]),"R11 A / B · 每组 64 条常见链"),
        ("完整下降",both(lambda s:s["down"]["task"][0]),"R11 A / B · 每组 256 次"),
        ("闭环同时满足硬指标",both(lambda s:s["chains"]["cycle"]["clean"][0]),"R11 A / B · 每组 128 条常见链"),
        ("肩速超限",both(lambda s:s["all"]["warning"]["shoulder_any"]),"R11 A / B · 每组 1,856 段，目标 0")]
    lead = ("站姿前缀下的多轮常见动作比 R6 稳定。站到地坐仍受指令路由和转场支撑影响。"
            "用同一份真实历史换说法，部分样本保持站姿，另一些会坐下但手脚穿地。"
            "保留 R11 的局部旋转连接和 200 槽计算，继续隔离研究。")
    notes = ["# Round 12 · 站姿续写与站坐动起",lead,"清单 SHA-256  `"+d["plan"]+"`"]
    nav,body = [],[]
    for part in content:
        nav.append('<a href="#'+part["id"]+'">'+escape(part["title"])+'</a>')
        body.append('<section id="'+part["id"]+'"><h2>'+escape(part["title"])+'</h2><p>'+escape(part["text"])+'</p>')
        notes.extend(["## "+part["title"],part["text"]])
        for t in part["tables"]:
            def cells(values):
                return "| "+" | ".join(values)+" |"
            notes += ["### "+t["title"],"\n".join([cells(t["columns"]),cells(["---"]*len(t["columns"])),
                                                     *[cells(r) for r in t["rows"]]]),t["note"]]
            body.append('<h3>'+escape(t["title"])+'</h3><div class="wide"><table><thead><tr>'+
                        "".join("<th>"+escape(n)+"</th>" for n in t["columns"])+"</tr></thead><tbody>")
            for values in t["rows"]:
                mark=' class="now"' if values[0].startswith("R11") else ''
                body.append("<tr"+mark+">"+"".join("<td>"+escape(q)+"</td>" for q in values)+"</tr>")
            body.append("</tbody></table></div>")
            if t["note"]:
                body.append("<p>"+escape(t["note"])+"</p>")
        body.append("</section>")
    nav.append('<a href="#files">视频分卷</a>')
    links = "".join('<a href="'+f["file"]+'">'+label+" · "+str(len(f["groups"]))+" 组</a>"
                    for label,f in volumes["pages"].items())
    cards = "".join(('<article class="red">' if i>=2 else "<article>")+heading+"<strong>"+value+
                    "</strong><small>"+note+"</small></article>" for i,(heading,value,note) in enumerate(facts))
    source = TEMPLATE.read_text(encoding="utf-8")
    for key,text in dict(NAV="".join(nav),LEAD=lead,CARDS=cards,CONTENT="\n".join(body),FILES=links,
                         DIGEST=d["plan"]).items():
        field="%%"+key+"%%"
        check(source.count(field)==1,"invalid report template")
        source=source.replace(field,text)
    return {"Round12_Report.html":source,"Round12_Notes.md":"\n\n".join(q for q in notes if q)+"\n"}


def run(verify):
    p = root()
    d, b, books = [load_json(p/f) for f in ("summary.json","diagnostics.json","volumes.json")]
    check(sha256(p/"summary.json")==b["binding"]==books["data"] and b["method"]==code("breakdown")
          and books["method"]==code("package") and sha256(p/"cases.csv")==d["sheet"], "changed inputs")
    routes=load_json(p/"routes.json")
    check(routes["method"]==code("routing","package") and routes["diagnostics"]==sha256(p/"diagnostics.json"),
          "routing viewer drift")
    books["pages"].update(routes["pages"])
    inputs = {f:sha256(p/f) for f in ("volumes.json","diagnostics.json","summary.json","routes.json")}
    files = {}
    for name,content in report(d,b,books).items():
        path=p/name
        if not verify:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(content)
        check(path.read_text(encoding="utf-8")==content,"changed report")
        files[name]=sha256(path)
    record(p/"reports.json",dict(method=code("report"), template=sha256(TEMPLATE), inputs=inputs, files=files),verify)
    print("REPORT_OK",files)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--verify",action="store_true")
    run(p.parse_args().verify)
