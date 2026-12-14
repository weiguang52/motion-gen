"""Render private HTML and a short Markdown audit from the same frozen tables."""
import argparse
import html
from pathlib import Path

from round1.codec import check, sha256
from round3.protocol import load_json, write
from .paths import root, SEEDS, code
from .evidence import tables, names, fmt


def dynamics():
    rows, paired = [], []
    for seed in SEEDS:
        doc = load_json(root()/f"dynamics_{seed}.json")
        check(doc["recipe"] == code("dynamics"), "changed angular diagnostics")
        for role, v in doc["values"].items():
            def pair(k):
                return " / ".join(fmt(z) for z in (v[k][1],v[k][-1]))
            rows.append([names(role), *(pair(k) for k in ("shift","rejoin","collar","elbow","hand","neck","base"))])
        for label, q in doc["pairs"].items():
            paired.append(["AB"[SEEDS.index(seed)]+" "+label, q["n"],q["cleared"],q["common"],q["new"],
                           *(fmt(x) for x in q["change"])])
    return {"angular":rows, "event_pairs":paired}


def register():
    header = {}
    def add(key, title, labels, note=""):
        header[key] = (title, labels.split("|"), note)
    main = "版本|原表达 200|换时长 200|原单侧 80|换单侧 80|交叉 256|扩展 192|整链 48|压力链 128"
    tasks = "版本|左挥|右挥|左指|右指|点头|摇头|拍手|抱臂|展臂|耸肩"
    ext = "版本|斜上指|喝水|举过头|双掌合十|敬礼|擦汗"
    add("core","统一参考骨架 · 任务通过数",main,
        "A、B 分别为训练种子 20261213、20261214。比较同一字母。原任务和换时长任务各含 200 条表达、200 条静止、200 条起立。单侧是表达的子集。")
    add("native","实际显示骨架 · 任务通过数",main,
        "从服务返回的旋转、平移与骨架重建。表达、地坐和边界须共同通过旧规则。通过旧规则仍可能挥动幅度不足。")
    add("guard","基础能力与切换保护",
        "版本|逐元素 160|原语义 160|静止 200|起立 200|接缝 600|多轮接缝 112|压力接缝 256|压力起立 128",
        "静止、起立、接缝中斜线左为原时长，右为换时长。无前缀逐元素复现与语义正确分别统计。")
    add("chains","多轮顺序 · 每项 16 链",
        "版本|起→挥|挥→起|点→拍→起|显示 起→挥|显示 挥→起|显示 点→拍→起|转身 >90° /48|压力转身 >90° /128",
        "下一段只使用上一段实际导出动作的最后 20 帧。压力链先挥 2.5 秒再起身。后两列越低越好。")
    add("primary","原时长 · 每项 20 条", tasks)
    add("swap","换时长 · 每项 20 条", tasks)
    add("ext","扩展集 · 参考骨架每项 32 条", ext)
    add("display","扩展集 · 实际显示每项 32 条",ext,
        "这是历次回归使用的 6 类动作，和本轮的 12 类匿名盲测分开统计。")
    add("angle","斜上指 · 显示骨架的方向分解",
        "版本|到位 32|高度不足|外展不足|伸展不足|位移不足|不同步|最高点中位 cm",
        "手腕相对同侧肩。外展 >18 cm、上举 >16 cm、臂长方向距离 >39 cm 须同时持续至少 9 帧，另查位移。原因可重叠。")
    add("wave","横摆充分性 · 左右与时长拆分",
        "版本|完整 128|显示且完整 128|3s 左 32|3s 右 32|6s 左 32|6s 右 32|宽度 cm|单程 s|压力完整 128",
        "交叉集固定前缀、种子和指令。宽度和单程为中位数。只抬手、手腕横向移动太小或缺乏折返可能通过旧表达分。")
    add("short","3 秒左挥 · 32 条逐条件复核",
        "版本|完整|无完整折返|宽度不足|单程不足|节奏越界|横移占比低|举手 s|宽度 cm|单程 s",
        "沿用 R10，至少 1 次可见转向，宽 ≥19.5 cm，单程幅度 ≥14.5 cm，单程 7–35 帧，横移占比 ≥55%。失败原因可重叠，后三项为中位数。")
    add("point","单次指向与回撤风险",
        "版本|单次 128|显示且单次 128|回撤风险 128|3s 左 32|3s 右 32|6s 左 32|6s 右 32|稳持 s",
        "角度、持续时间和回撤沿用 R10 的独立诊断。几何风险不等同于人工判断。")
    add("clap","拍手 · 动作与节奏",
        "版本|原通过 20|原反复 20|原间隔 s|换通过 20|换反复 20|换间隔 s",
        "反复拍手事件和原任务通过数是不同判据，间隔为有效事件的中位数。")
    add("pairs","同输入配对差，百分点及其 95% 区间",
        "比较|原表达|换时长|交叉单侧|完整横摆|新增 / 丢失|单次指向|新增 / 丢失",
        "按 8 个原始来源整组有放回重抽。前三项 5,000 次，后两项 10,000 次。两个种子单列。样本相关且来源有限，区间描述本次波动。")
    add("launch","前 24 帧的内部肩速 · 每种子 2,016 次续写",
        "版本|P50|P95|P99|最大值|前 24 超线|前 15 超线|接缝超线|后段超线|全段内部超线",
        "单位 °/s。每次取左右肩全部内帧相邻旋转的最大测地角乘 30。超线为严格大于 1,000°/s，每次续写最多记 1，前 15 是前 24 的子集。接缝单记。")
    add("joint","异常是否转移 · 各项最大值",
        "版本|接缝肩速|前 15 肩速|后段肩速|世界肩速|相邻速差|腕步长 cm|接缝腕步长 cm",
        "前 24 帧内检查世界坐标的肩部旋转与腕部单帧位移。速差为相邻角速度大小之差的绝对值。后段从生成第 24→25 帧开始。")
    add("burst","前 24 帧超线分布","版本|原任务 600|换时长 600|交叉 256|扩展 192|多轮 112|压力 256")
    for x, label in (("95","挥右手"),("91","向右指")):
        add("item"+x,"原评审 #"+x+" · "+label+" · 3 秒",
            "版本|接缝 °/s|起势峰值 °/s|后段峰值 °/s|起势腕步长 cm|显示通过|幅度或稳持通过",
            "按原评审索引追溯输入和动作 ID。最后一列分别检查挥手完整横摆或指向单次稳持。")
    add("angular","局部关节变化 · 每格为 P95 / 最大值，°/s",
        "版本|转向速差|衔接窗口肩|锁骨|肘|腕|头颈|根腿躯干",
        "转向速差比较相邻两次旋转增量，能发现等速反向。衔接窗口为生成第 16→17 至 21→22 帧，覆盖 18 帧约束退出附近。其余关节检查前 24 帧。")
    add("event_pairs","同输入起势事件迁移",
        "种子 / 类型|次数|消失|仍在|新增|速度差 P05|P50|P95",
        "依次为全部续写、单段、链式续写。速度差为 R11 减 R10。链式后续历史随上一段输出变化，不能视为相同初态的独立对照。")
    add("safety","穿地与转身复核 · 原 / 换时长",
        "版本|足 <−5 cm|手 <−5 cm|前 6 帧手|后续手|手 <−10 cm|起立转向 >90°|起立角速 >740°/s",
        "前五列按帧计，原任务和换时长任务各 81,000 帧，最后两列按各 200 次起立计。网格几何来自模型的刚性手与足。")
    add("contact","动作中网格相交的片段数",
        "版本|拍手 20|敬礼 32|喝水 32|擦汗 32|换时拍手 20|合十 32",
        "复用逐帧三角面测试，检查对应的掌对掌或手对头。相交可用于定位复核，不能判断接触力和主观自然度。")
    add("blind","匿名试题的一致性与几何检查",
        "版本|片段|接缝|保持低位|起势超线|起势 P95|起势最大|后段超线|腕最大移动中位 cm",
        "每个版本双种子各 96 条，组成 192 对。这里的低位、接缝和腕位移只用于查异常，语义与自然度须由看片者独立打分。")
    add("timing","单并发回环 HTTP · P50 / P95，毫秒",
        "版本|首轮热|首轮冷|重启热|重启冷|重启一致 80",
        "每轮 80 个请求条件，依次测文本缓存未命中和命中。两者均重新生成，关闭成品缓存。最后一列是相同条件的动作哈希一致数。")
    add("duration","按时长拆分 · 每格 40 条的 P50 / P95，毫秒",
        "版本及轮次|3 秒热|3 秒冷|6 秒热|6 秒冷")
    add("parity","计算一致性与服务启动开销",
        "版本及轮次|Graph 次数|探针|最大位置差 mm|启动墙钟 s|编译 s",
        "R11 比较计算长度 200 与原 360 的有效结果，包含 75、90、180 帧。启动墙钟和编译分开列示，冷请求指文本未命中。")
    add("latency_ci","同请求时延差的中位数与 95% 区间，毫秒",
        "种子及轮次|请求对|热差|冷差",
        "同序号相减再取中位数，负值更快。每轮按 80 个请求重抽 5,000 次，未估计跨设备误差。")
    add("stages","同一批 96 条开发样本 · 9 种干预",
        "干预|A 超线|B 超线|A 最大|B 最大|A 接缝最大|B 接缝最大",
        "除注明版本外使用 R10 同份权重、文本、噪声和历史。前 15 步与末步指扩散求解步数。8 帧与 20 帧指时间轴上的历史约束释放范围。")
    add("basis","原 R10 历史混合后的 6D 基底",
        "种子 · 求解步|突变组 σ|其余 σ|突变组峰值|其余峰值|本步超线|与最终共有",
        "σ 为 3×2 基底最小奇异值在双肩和前 24 帧的最小值，按最终是否超线分组取中位数。噪声阶段的估计不等于导出动作。")
    add("trials","六个开发候选与 R10 对照",
        "版本|通过 264|接缝 264|完整挥手|稳持指向|反复拍手|显示敬礼|接缝峰值|内部峰值|相邻速差",
        "先检查接缝、突变、相交和动作底线，再比较两个种子中较差的速差与峰值。两种子共用 b18，正式集和盲测均未参与筛选。")
    add("sources","真实样本覆盖 · 已排除镜像视图",
        "轮次与动作|条|来源|已知演员|未知条数|≥3 秒|≥6 秒|动作核 ≥6 秒|完整波形|向上文本|向上轨迹",
        "条数、来源数和历史训练抽中次数分开。演员按已有标注计。向上轨迹使用沿用的三项几何条件，不能替代文字标注。")
    add("exposure","R10 真实更新日志中的抽样次数",
        "阶段与动作|总抽中|来源|镜像|≤75 帧|180 帧|单来源最高",
        "W 为时间残差，C 为最后的通道校正。包含同一来源的重复抽取、不同窗口和镜像。")
    labels = "种子与条件|来源|帧|R8 °|R9 °|W °|C °|W 下界 %|C 下界 %|C 改善条数"
    add("capacity","已知目标的固定状态诊断 · 三个噪声位置",labels,
        "无梯度，用同一组真实未镜像样本、同一 x、文本与时间。角误差按可监督关节计。W 下界以 R8 六维平方误差为分母，C 下界以 W 剩余误差为分母。")
    add("components","分动作端点误差 · t = 0.5",labels,
        "每样本每通道独立最小二乘给出乐观下界。C 改善条数按相对 W 的六维误差下降统计。与完整的 16 步生成质量分开解释。")
    return header


SECTIONS = (
    ("summary", "结论", "如何判断这次修改", ("core","native","guard"),
     "本轮把起势突变、动作理解与延迟分开验收。R10 的问题在历史与生成段交界之后出现，只测最后一帧到第一帧会漏报。每个版本每个种子共 2,016 次续写，含同源任务与链内调用，分母不代表独立动作来源数。"),
    ("onset", "起势", "从接缝追到手臂离开历史姿势", ("item95","item91","launch","burst","joint","angular","event_pairs"),
     "95 是挥右手，91 是向右指。先在评审页对照 R10 A 与 R11 A，然后逐帧看峰值前后，再切换 B。P 为 R11 起势峰值所在链，相同链合并展示。RA、RB 为 R10 各自的最大值样本。FA、FB 查横摆不足，CA、CB 查扩展集的网格相交。"),
    ("movement","动作","幅度、方向、节奏与整链",("wave","short","point","angle","clap","chains","pairs"),
     "主任务成功不保证横摆够大、指向不回撤或拍手够快。按实际输出检查动作细节，同时列出在相同输入上新增和失去的成功样本。"),
    ("detail","分项","逐类结果与接触风险",("primary","swap","ext","display","safety","contact"),
     "旧的扩展任务持续用于历史版本比较，包含斜上指和敬礼。身体动作和手部网格分别复核。原模型未建模每根手指，不能由骨架判断物体存在或实际受力。"),
    ("generalization","盲评","全新日常任务仍需人工评分",("blind",),
     "12 类动作，每类 2 套措辞，3 秒与 6 秒各占一半，分配到 8 组隔离历史。R8 和 R11 按种子、历史、指令、噪声和时长配对。每类每种子 8 对，左右位置各 4 次。已审计的本项目微调与历史评测文本中没有这些目标，无法排除预训练见过类似动作。精简页只按随机编号与时长抽取，未按生成结果筛片。"),
    ("speed","速度","单流服务与反序重启",("timing","duration","latency_ci","parity"),
     "RTX 4090，FP32，CFG 5，16 步 CUDA Graph，30 fps。首轮依次测 R10 A、R11 A、R10 B、R11 B，再逆序重启。R11 保留 360 槽位中的文本旋转位置，计算 20 帧历史加至多 180 帧有效未来，跳过多余掩码段。比较版本整体开销，不能把所有差值归因于单个算子。"),
    ("mechanism","机理","把突变定位到历史释放",("stages","basis","trials"),
     "反复在六维坐标中混合历史与预测方向时，两个基向量可能缩短或趋于共线，正交化会把小变化放大。关闭整段历史约束能缓解内部尖峰，却会破坏接缝。b18 只在表达时释放双臂八个局部关节，在末步按连续四元数路径与进入速度连接 18 帧，再重建相对位置。保留下身、头颈及原接触处理。"),
    ("evidence","数据与容量","为什么细节仍会互相牵制",("sources","exposure","capacity","components"),
     "冻结主干与旧局部分支后，W 学习三帧池化再插值的整窗残差，C 以共享条件给每通道增加常量、预测端点与局部均值的组合。C 的自由系数按片段与通道产生，无法直接指定任意逐帧的修正量。共同测试状态上的误差分解除去部分采样差异，不足以证明必须增大整个 DiT。"),
)


def attribution(row):
    name = row[0]
    if name.startswith(("R11 ","b18 ")):
        return "candidate"
    if name.startswith(("R6 ","R8 ","R9 ")) or name[:3] in ("R6_","R8_","R9_"):
        return "archive"
    return ""


def grid(key, values, md=False):
    title, cols, note = register()[key]
    check(len(values) > 0 and all(len(line) == len(cols) for line in values), "wrong table width "+key)
    if md:
        def line(fields):
            return "| "+" | ".join(str(v) for v in fields)+" |"
        return "\n".join(["### "+title,"",note,"",line(cols),line(["---"]*len(cols)),*map(line,values)])
    def cells(v, head):
        data = []
        for i, cell in enumerate(v):
            tag = "th" if head or i==0 else "td"
            attr = (' scope="col"' if head else ' scope="row"') if tag=="th" else ""
            data.append("<"+tag+attr+">"+html.escape(str(cell))+"</"+tag+">")
        return "".join(data)
    body = []
    for row in values:
        cls = attribution(row) if key not in ("sources","blind","capacity","components") else ""
        body.append(f'<tr class="{cls}">'+cells(row,False)+"</tr>")
    return (f'<section id="{key}"><h3>{title}</h3><p>{note}</p>'
            f'<div class="scroll" tabindex="0" role="region" aria-label="{title}"><table>'
            '<thead><tr>'+cells(cols,True)+'</tr></thead><tbody>'+"".join(body)+'</tbody></table></div></section>')


def bars(rows):
    top = max(1,max(row[5] for row in rows))
    out = ['<section><h3>出现过内部起势超线的续写次数</h3>'
           '<p>同一量程，按 A、B 排列。每一项分母为 2,016 次。</p><div class="peak">']
    for row in rows:
        name,count = row[0], row[5]
        out.append(f'<div class="{attribution(row)}"><span>{name}</span>'
                   f'<meter min="0" max="{top}" value="{count}"></meter><b>{count}</b></div>')
    return "".join(out)+"</div></section>"


def both(rows,n):
    return " / ".join(str(r[n]) for r in rows if r[0].startswith("R11 "))


def document(values, selection, note):
    items = [
        ("R11 起势超线 · A / B", both(values["launch"],5), "每种子 2,016 次"),
        ("R11 完整横摆 · A / B", both(values["wave"],1), "每种子 128 次"),
        ("R11 首轮热 P50 · ms", " / ".join(r[1].split(" / ")[0] for r in values["timing"]
                                    if r[0].startswith("R11 ")), "每种子 80 次"),
        ("新动作语义", "待人工盲评", "12 类 · 192 对")]
    stats = '<div class="stats">'+"".join(f"<div><small>{a}</small><strong>{b}</strong><span>{c}</span></div>"
                                            for a,b,c in items)+"</div>"
    links, parts = [], []
    check({k for v in SECTIONS for k in v[3]} == set(values) == set(register()), "missing report section")
    for pos, (slug,link,title,keys,desc) in enumerate(SECTIONS,1):
        links.append(f'<a href="#{slug}">{link}</a>')
        parts.append(f'<article id="{slug}"><h2><b>{pos:02d}</b>{title}</h2><p>{desc}</p>')
        if slug=="summary":
            parts.append('<p class="callout">'+html.escape(note)+'</p>')
            parts.append(bars(values["launch"]))
        if slug=="generalization":
            parts.append('<p><a href="Round11_Blind_Quick.html">速览与试评</a> · '
                         '<a href="Round11_Blind.html">全量评分</a>。先评语义，再评自然度。'
                         '下载 JSON 保存进度，切换页面后可重新导入。当前未解盲。</p>')
        parts.extend(grid(k,values[k]) for k in keys)
        parts.append("</article>")
    t = Path(__file__).with_name("report.html").read_text()
    return (t.replace("__STATS__",stats).replace("__LINKS__","".join(links))
            .replace("__SECTIONS__","\n".join(parts)).replace("__SELECTION__",selection))


def run(verify):
    f = root()/"selection.json"
    check(load_json(f)["stage"] == "b18", "unexpected selection")
    media = {path:sha256(root()/path/"pages.json") for path in ("blind","review")}
    values = {**tables(), **dynamics()}
    digest = sha256(f)
    note = headline(values)
    body = document(values,digest,note)
    summary = ["# 地坐续写 · Round 11",note,
               "A 和 B 是训练种子 20261213 与 20261214。匿名页 A 和 B 仅为屏幕位置。"
               "每个版本每个种子含 2,016 次常规续写，另设 96 对日常动作试题。"
               "回归未使用新盲测的语义评分。", "选型校验值 `"+digest+"`"]
    for k in ("core","native","guard","wave","short","point","angle","clap","item95","item91","launch","joint",
              "event_pairs","safety","contact","blind","timing","duration","parity","stages","capacity"):
        summary.append(grid(k,values[k],True))
    files = {"Round11_Notes.md":"\n\n".join(summary).strip()+"\n", "Round11_Report.html":body}
    record = dict(model=digest, files={}, media=media,
                  logic=code("report","evidence","dynamics"), style=sha256(Path(__file__).with_name("report.html")))
    for name, data in files.items():
        dest = root()/name
        if verify:
            check(dest.read_text()==data,"report content changed")
        else:
            check(not dest.exists(),"existing report")
            dest.write_text(data)
        record["files"][name] = sha256(dest)
        print("REPORT",name,len(data))
    path = root()/"reports.json"
    if verify:
        check(load_json(path)==record,"changed report")
    else:
        write(path,record)


def headline(v):
    def old(key, col):
        return " / ".join(str(r[col]) for r in v[key] if r[0].startswith("R10 "))
    return ("在同一批续写中，两种子起势肩速超过 1,000°/s 的次数由 "
            +old("launch",5)+" 变为 "+both(v["launch"],5)+"。完整横摆由 "
            +old("wave",1)+" 变为 "+both(v["wave"],1)+"（各 128 次）。"
            "3 秒左挥各 32 次，通过 "+both(v["short"],1)+"。斜上指各 32 次，方向通过 "
            +both(v["angle"],1)+"。保留为研究候选，暂不替换服务。"
            "独立盲评者请直接打开匿名页。原评审可先看 95、91 和起势峰值片段。")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify",action="store_true")
    run(p.parse_args().verify)
