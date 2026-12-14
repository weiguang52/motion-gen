"""Reproduce the offline report and tables directly from the checked evidence."""
import argparse
from html import escape
from pathlib import Path

import numpy as np

from round1.codec import check, sha256, read_npz, decode201
from round3.metrics import geodesic
from round12.audit import motion
from round3.protocol import load_json
from round12.plan import CN, COMMON
from .paths import root, prior, code, record, SEEDS, ROLES

TEMPLATE = Path(__file__).with_name("report.html")
ALL = tuple(f"{name}_{s}" for name in ("r6","r11","r13") for s in SEEDS)
LABELS = dict(zip(ALL, ("R6 A","R6 B","R11 A","R11 B","R13 A","R13 B")))
COMPARE = ALL[2:]


def counts(x):
    return " / ".join(str(v) for v in x)


def fmt(x):
    return f"{x:.2f}"


def trend(x):
    return " → ".join(str(z) for z in x)


def clearance(curves, rows):
    """Separate sub-threshold contact from the fixed -5 cm failure definition."""
    groups = {}
    for phase in ("single","multi","down","seated","up","all"):
        data = [curves[k] for k, r in rows.items() if phase in ("all",r["phase"])]
        check(data and all(t.ndim==2 and t.shape[1]==4 and len(t)>24 and np.isfinite(t).all()
                           for t in data), "invalid clearance timeline")
        count = [sum(bool(t[offset:,i].min()<-.01) for t in data) for i in (2,1) for offset in (0,6,24)]
        y = np.percentile([np.median(t[-15:,3]) for t in data],95)
        groups[phase] = [len(data), *count, 100.*float(y)]
    return groups


def gap_span(track):
    """Longest unsupported interval and its zero-based start in a generated segment."""
    check(track.ndim==2 and track.shape[1]==4 and len(track)>0 and np.isfinite(track).all(),
          "invalid surface record")
    edges = np.diff(np.r_[0,(track[:,0]>.03).astype(int),0])
    starts = np.flatnonzero(edges==1)
    lengths = np.flatnonzero(edges==-1)-starts
    if not len(starts):
        return 0,0
    k = int(lengths.argmax())
    return int(lengths[k]),int(starts[k])


def air_gaps(curves, rows):
    """A separate diagnostic for floating and contact sensitivity. No scoring overrides."""
    out = {}
    levels = (2,3,4,5)
    seat = []
    known = {}
    for phase in ("down","seated","up"):
        group = [(cid,r,curves[cid]) for cid,r in rows["rows"].items() if r["phase"]==phase]
        check(len(group)==256 and all(len(a)==r["n"] for _,r,a in group), "incomplete contact study")
        spans = []
        for cid,r,a in group:
            spans.append(gap_span(a)[0])
            if phase=="seated":
                before = curves[r["chain"]+"-1"]
                near = [(np.abs(a[-15:,3])<=cm/100.).sum()>=12 for cm in levels]
                landed = [(np.abs(before[-15:,3])<=cm/100.).sum()>=12 for cm in levels]
                seat.append((r["n"], near))
                test = rows["chains"][r["chain"]]["clean"]
                if test is not None:
                    known[cid]=[bool(x and y and test) for x,y in zip(near,landed)]
        out[phase] = [sum(n>=i for n in spans) for i in (1,6,12,30)]+[max(spans)]
    check(len(known)==128 and sum(n==90 for n,_ in seat)==128, "unbalanced seat diagnostics")
    out["thresholds"] = [[cm, *[sum(int(a[j]) for n,a in seat if n==t) for t in (90,180)],
                          sum(int(a[j]) for _,a in seat),sum(int(a[j]) for a in known.values())]
                         for j,cm in enumerate(levels)]
    return out


def shoulder_curve(clip):
    """Internal shoulder angular speed by landing frame. Entry 0 is the seam."""
    x = np.concatenate([clip["past"][-1:], clip["native"]])
    pose = decode201(x, clip["rest"])["pose_mats"][:,16:18].astype(float)
    return geodesic(pose[1:], pose[:-1]).max(1)*30.


def tables(d, z):
    from round12.report import ratio, number, pair, STAGES
    v = d["roles"]
    full = z["ledger"]
    chapters = []

    def block(key, title, text):
        chapters.append(dict(id=key, title=title, text=text, tables=[]))

    def table(title, fields, rows, note=""):
        data = [[str(t) for t in r] for r in rows]
        names = fields.split()
        check(data and all(len(r)==len(names) for r in data), "incomplete "+title)
        chapters[-1]["tables"].append(dict(title=title,columns=names,rows=data,note=note))

    block("core","闭环实测","A 和 B 对应 20261213、20261214 两个已有权重种子。本轮训练 0 步。"
          "沿用 16 段真实站姿尾帧、文本、噪声和时长，复用已校验的 R6 与 R11 对照。每组 1,856 次真实 HTTP 调用。"
          "多轮只回送该版本上一次导出的最后 20 帧。上一步做错也继续，未替换历史或重选样本。")
    table("有动作判据的任务","组别 站姿单轮 站姿三段全对 完整下降 地坐表达 完整起立 闭环全对 闭环含硬指标",
          ([LABELS[k],ratio(v[k]["single"]["task"]),ratio(v[k]["chains"]["multi"]["task"]),
            ratio(v[k]["down"]["task"]),ratio(v[k]["seated"]["task"]),ratio(v[k]["up"]["task"]),
            ratio(v[k]["chains"]["cycle"]["task"]),ratio(v[k]["chains"]["cycle"]["clean"])] for k in ALL),
          "完整下降和起立各计 256 次。常见动作闭环计 128 链，需全程顺序、入口、目标姿态、动作本身和接缝同时通过。"
          "最后一列还排除肩速、转向和足底掌指深穿风险。自动规则不能评价主观自然度。")
    table("全部结构与域外表达","组别 单轮姿态/704 三段结构/128 闭环结构/256 闭环结构含硬指标/256 域外坐姿保持/128",
          ([LABELS[k],v[k]["single"]["structure"],v[k]["chains"]["multi"]["pose"],
            v[k]["chains"]["cycle"]["pose"],v[k]["chains"]["cycle"]["technical"],v[k]["seated"]["ood_pose"]]
           for k in ALL),
          "每组还有 384 条单轮、64 条三轮、128 条闭环含未微调表达。这些只计结构和风险，12 类域外语义保持待审。")
    table("不同说法与时长","组别 T1/64 T2/64 T3/64 T4/64 下降3秒/128 下降6秒/128",
          ([LABELS[k],*[v[k]["forms"][str(i)]["down"]["task"][0] for i in range(4)],
            *[v[k]["down"]["seconds"][n]["task"][0] for n in ("3","6")]] for k in ALL),
          "T1 为 sits down on the floor，T2 为 sits on the floor，T3 包含站立、坐下与坐稳，"
          "T4 为 lowers from standing to a seated position on the ground。四种表述共享同组输入。")
    paired = d["paired"]
    table("相对 R11 的配对差","组别 任务 新增通过 新增未过 差值百分点 95%区间",
          ([LABELS[k],name,a["gain"],a["loss"],a["points"]," 至 ".join(map(str,a["interval"]))]
           for k in ROLES for field,name in (("single","站姿单轮"),("multi_chain","站姿三段"),
             ("seated","地坐表达"),("cycle_clean_chain","含硬指标闭环"))
           for a in [paired[k]["r11"][field]]),
          "按 16 个起始历史聚类，整组有放回抽样 5,000 次。两份权重种子分别报告，区间仅描述本题组。")
    block("balance","站姿与漂移","侧倾和前倾在骨盆水平朝向与重力组成的局部坐标中计算，"
          "躯干取骨盆到颈部，骨盆取自身向上轴。肩差为左减右，横移为 22 关节分段质量中心估计相对双侧足踝中心的横向偏移。"
          "无测力台数据，不能据此判定动力学稳定。")
    b = z["balance"]
    table("全段偏斜的 P95","组别 范围 躯干侧倾° 躯干前倾° 骨盆侧倾° 骨盆前倾° 肩差cm 横移cm",
          ([LABELS[k],name,*map(fmt,b[k][phase]["bias"]["absolute"][2][:6])]
           for phase,name in (("single","单轮 704 段"),("multi","三轮 384 段")) for k in ALL),
          "先取每段有符号中位数，再取绝对值，最后跨片段计算 P95。包含开头回正阶段，长短片权重相同。"
          "肩差受单侧抬手影响，需与骨盆、躯干一起判断。")
    table("三轮各自末 12 帧偏斜 P95","组别 躯干侧倾° 躯干前倾° 骨盆侧倾° 骨盆前倾° 肩差cm 横移cm",
          ([LABELS[k],*[trend(fmt(b[k][p]["tail"]["absolute"][2][i]) for p in ("first","second","last"))
           for i in range(6)]] for k in COMPARE),
          "每一轮 128 段。统计每段末 12 帧的有符号中位数，再取绝对值衡量偏斜。")
    table("末段变化与足部位移","组别 躯干侧倾Δ° 骨盆侧倾Δ° 肩差Δcm 横移Δcm 踝位移P95cm 单轮腕幅P50cm",
          ([LABELS[k],*[fmt(b[k]["last"]["chain"]["change_abs"][i]) for i in (0,2,4,5)],
            fmt(z["stability"][k]["chain_ankle_cm"][1]),
            fmt(z["stability"][k]["groups"]["single"]["excursion_cm"][0])] for k in COMPARE),
          "Δ 取同链第 3 轮与第 1 轮末段绝对偏差之差的均值，负值表示减小。"
          "踝位移取相对原始历史末帧的水平最大距离，腕幅取腕相对胸部位置变化峰值。")
    table("三类原因的单因素隔离","组别 方案 躯干侧倾° 骨盆侧倾° 骨盆前倾° 肩差cm 横移cm",
          ([LABELS[k],label,*[fmt(m[i]) for i in (0,2,3,4,5)]]
           for mode,label in (("original","原 R11"),("no_lean","停用 lean"),("unpin","解除持续固定"),
                             ("native_upper","停用上肢融合"))
           for k in COMPARE[:2] for m in [z["probe"][k][mode]["all"]["bias"]["absolute"][2]]),
          "每份权重 32 个单轮和 96 个多轮输入，分别固定 R11 当次真实历史，不让干预影响下一轮，共 1,024 次。"
          "重放对照容许数值舍入。持续固定对历史歪斜的保留作用最大，停用 lean 或上肢融合都不足以纠正。"
          "R13 以重力和双足为绝对参考，按低频倾斜分配骨盆与脊柱修正，逐步回正并保留上肢动态。")
    block("support","路由和支撑","读取当前支撑与目标变化，区分保持、下降和起立。明确的地坐请求释放支撑。"
          "已站立时收到重复起立请求，保留站姿。纯起立转为安静保持，复合表达保留原句。"
          "明确家具转场和多次切换的描述交给自由路径，未实现任意长句自动拆段。")
    table("同一批旧起立输入重新请求","权重 状态 输入数 实际保持站姿 实际地坐入口 完整地坐起立 站立终点 接缝通过 原肩速超线 新肩速超线",
          ([LABELS[k],label,g["n"],g["held"],g["low"],g["task"],g["end"],g["seam"],
            g["before"]["peak_events"],g["after"]["peak_events"]]
           for k in ROLES for state,label in (("stand","站立"),("floor","地坐"),("unknown","待定"))
           if state in z["repeat"][k] for g in [z["repeat"][k][state]]),
          "逐条使用 R11 原起立调用的历史、句子和种子。分类按末帧，地坐入口另按原稳定窗口检查。"
          "已站立保持单独计数。肩速比较取段内峰值。该实验独立于主表，保留旧历史本来的接触错误。")
    table("原始网格在各阶段的最低高度","组别 阶段 条数 足深穿 掌指深穿 足最低cm 手最低cm 髋区近地",
          ([LABELS[k],STAGES[phase],s["n"],s["warning"]["feet"],s["warning"]["hands"],
            s["contact"]["feet"]["min_cm"],s["contact"]["hands"]["min_cm"],
            s["near"] if phase in ("down","seated") else "—"]
           for k in COMPARE for phase in ("down","seated","up","all") for s in [v[k][phase]]),
          "每帧重算 24,256 个顶点，按 2,892 个足部点和 4,598 个手部点的最低高度低于 −5 cm 计深穿。"
          "负值仍代表轻微穿地。髋区取根周围 20 cm 的近端网格，末 15 帧至少 12 帧最低点距地不超过 3 cm。"
          "后者是额外观察，不代表承重。历史高度不改，支撑调整发生于最后一次速度场更新。")
    table("更浅的穿地与髋区距离","组别 阶段 段数 足低于−1cm 足第7帧起 足第25帧起 手低于−1cm 手第7帧起 手第25帧起 髋区末段P95cm",
          ([LABELS[k],STAGES[phase],a[0],*a[1:7],fmt(a[7]) if phase in ("down","seated") else "—"]
           for k in COMPARE for phase in ("single","multi","down","seated","up","all")
           for a in [z["mild"][k][phase]]),
          "三个起点均统计之后任一帧低于 −1 cm 的片段，子集互相包含。主表的 −5 cm 深穿检查仍覆盖每一个返回帧。"
          "髋区取末 15 帧最低点的中位数，再取片段间 P95。短暂离地和轻微穿地都需要看片。")
    table("整个身体离地的连续时长","组别 阶段 至少1帧 至少6帧 至少12帧 至少30帧 最长帧数",
          ([LABELS[k],STAGES[phase],*z["gaps"][k][phase]]
           for k in COMPARE for phase in ("down","seated","up")),
          "各阶段 256 条。逐帧取全身网格最低点，连续高于地面 3 cm 计一次区间。"
          "按各段最长区间分档，12 帧为 0.4 秒。正向离地独立于负向穿地。")
    table("髋部接近地面的敏感性","组别 容差cm 表达3秒/128 表达6秒/128 表达总计/256 常见闭环另含两次近地/128",
          ([LABELS[k],*v] for k in ROLES for v in z["gaps"][k]["thresholds"]),
          "表达末 15 帧中至少 12 帧髋部最低点在给定容差内。最后一列额外要求落座末段也满足这一条件，"
          "并保留常见任务语义和所有硬指标。不同表达时长对应不同的动作和历史分布，不据此推断因果。"
          "附加观察不修改主验收。")
    table("全量及历史干净子集","组别 范围 样本 有效下降 足深穿 掌指深穿 任一深穿",
          ([LABELS[k],label,len(vals),sum(x["task"] for x in vals),sum(x["warning"]["feet"] for x in vals),
            sum(x["warning"]["hands"] for x in vals),
            sum(x["warning"]["hands"] or x["warning"]["feet"] for x in vals)]
           for k in COMPARE for label,pick in (("全部",False),("干净",True))
           for vals in [[r for r in full[k]["rows"].values() if r["phase"]=="down" and
                    (not pick or r["prefix"] in z["ablation"][k.replace("r11","r13")]["clean"])]]),
          "沿用 R12 已记录的 S03、S05、S08、S09、S12、S13，输入 20 帧手脚均无深穿。"
          "其余 10 个输入映射到展示骨架时有足部历史缺陷，全部保留在主结果。")
    block("ablation","接触组件贡献","同一条下降各保存一次最后一步的输入。按单项去除和分层加回两种方式重算，"
          "重走 20 帧历史、旋转与平移滤波和高度基准，再对照实际导出的网格。每格按 A / B 分开列出。"
          "分层结果取决于加入顺序，单项去除能暴露其他组件能否补偿该项。")
    table("全组件重放一致性","组别 独立请求逐元素相同 终点最大差 平移最大差m 旋转6D最大差 关节相对位置最大差m",
          ([LABELS[k],str(a["exact"])+"/256",*[f'{a["parity"][f]:.3g}' for f in
            ("endpoint","translation","six","fk")]] for k in ROLES for a in [z["ablation"][k]]),
          "两次完整请求的逐元素比较独立于离线终点重算。重算要与真实网格同时满足高度误差和深穿分类检查。")
    modes = (("pace","自适应时间分配"),("contact","学习式接触修正"),("window","手掌窗口"),
             ("support","支撑面调整"),("settle","落座时足部就位"),("sole","足底约束"),
             ("palm","掌指约束"),("surface","全表面剩余修正"),("gap","持续离地修正"))
    def component(title, options):
        def cell(tag, sub, key, subfield=None):
            values = [z["ablation"][k]["effects"][tag][sub][key] for k in ROLES]
            return counts(x if not subfield else x[subfield] for x in values)
        table(title,"方案 完整下降/256 足深穿/256 手深穿/256 任一深穿/256 第7帧起任一深穿 干净下降/96 干净任一/96 髋区近地/256 足最低cm 手最低cm",
              ([label,cell(tag,"all","task"),cell(tag,"all","foot","deep"),cell(tag,"all","hand","deep"),
                cell(tag,"all","deep"),cell(tag,"all","late"),cell(tag,"clean","task"),cell(tag,"clean","deep"),cell(tag,"all","seat"),
                cell(tag,"all","foot","worst_cm"),cell(tag,"all","hand","worst_cm")]
               for tag,label in options))
    component("单独关闭一项", [("full","完整")]+[("no_"+k,"去掉"+label) for k,label in modes])
    component("同一时间分配下逐层开启", [("through_bandwidth","保留基础平滑与边界")]+
              [("through_"+k,"再加"+label) for k,label in modes[1:-2]]+
              [("no_gap","再加全表面修正"),("full","再加持续离地修正")])
    block("arm","接缝和肩速","局部肩旋转用相邻帧的测地角乘以 30。R11 的 18 帧旋转连接扩展至下降和起立。"
          "快速变化区再用连续符号的四元数邻域均值抑制孤立跳变，慢速手臂保留。"
          "起势取生成前 24 帧内的 23 次增量，边界单独计入全程。")
    table("全表硬指标","组别 通过接缝/1856 最大关节位移cm 最大根位移cm 接缝角速峰值 起势超线 含边界全程超线 单段转向超90° 闭环转向超90°",
          ([LABELS[k],s["n"]-w["seam"],fmt(q["joint_m"][-1]*100),fmt(q["root_m"][-1]*100),
            fmt(q["seam_dps"][-1]),w["onset"],w["shoulder_any"],w["turn"],v[k]["chains"]["cycle"]["turn"]]
           for k in ALL for s in [v[k]["all"]] for q,w in [(s["quantiles"],s["warning"])]),
          "接缝要求前三次跨帧角速 ≤720°/s，首帧关节位移 ≤16 cm 且根位移 ≤8.5 cm。肩速超线定义为大于 1,000°/s，"
          "它是人体动作诊断线。转向检查保留段内与整条链两种口径。")
    table("局部肩峰分布，单位 °/s","组别 阶段 起势P50 起势P95 起势P99 起势最大 段内P95 段内最大 含接缝超线",
          ([LABELS[k],STAGES[phase],*map(number,q["onset"]),number(q["peak"][1]),
            number(q["peak"][-1]),v[k][phase]["warning"]["shoulder_any"]]
           for k in COMPARE for phase in ("down","seated","up","all") for q in [v[k][phase]["quantiles"]]))
    table("旧问题原编号回查","组别 链与段 肩峰°/s 段内峰帧 接缝最大位移cm 根位移cm 接缝角速°/s 接缝",
          ([LABELS[k],cid,number(x["peak"]),x["peak_frame"]+1,fmt(100*x["joint_m"]),fmt(100*x["root_m"]),
            number(x["seam_dps"]),"失败" if x["warning"]["seam"] else "通过"]
           for cid in ("C14_0_1_3-3","C02_1_0_0-2","C10_0_0_2-2") for k in COMPARE
           for x in [full[k]["rows"][cid]]),
          "段内峰帧从 1 起算。闭环后两段的输入随上一段的输出而变，不能把全链改善单独归因于平滑器。")
    table("同一帧复核 · C14_0_1_3 的第 3 段","组别 第8帧 第9帧 第10帧 第11帧 段内峰帧",
          ([LABELS[k],*map(number,z["spot"][k][7:11]),1+full[k]["rows"]["C14_0_1_3-3"]["peak_frame"]]
           for k in COMPARE),
          "直接重解码各自的输出旋转，单位 °/s。以该段第一帧为 1，段内第 9 帧对应含 20 帧历史的整条视频第 209 帧。"
          "峰值对应的帧可以改变。")
    block("regression","旧任务与语义","重启后每个种子重跑 2,016 条固定回归和 96 条域外地坐请求。"
          "保持原有判据和分母，多轮只用本版上一次真实结果。主集及交换集的分项行属于上方总计，不能累加。")
    group_names = (("core","核心合计"),("primary_express","主集表达"),("primary_hold","主集静止"),
                   ("primary_rise","主集起立"),("swap_express","交换表达"),("swap_hold","交换静止"),
                   ("swap_rise","交换起立"),("novel","原扩展题"),("crossed","交叉输入"),
                   ("turns","双段逐段"),("stability","连续性逐段"),("blind","域外仅测地坐"))
    table("旧地坐与多轮回归","组别 子集 段数 R11通过 R13通过 新增通过 新增未过 R13接缝通过 R13肩峰超线",
          ([LABELS[k],name,g["n"],g["before"][field],g["after"][field],g["wins"] if tag!="blind" else "—",
            g["losses"] if tag!="blind" else "—",g["after"]["seam"],g["after"]["shoulders"]["peak_events"]]
           for k in ROLES for tag,name in group_names for g in [z["ground"][k][tag]]
           for field in ["support" if tag=="blind" else "ok"]),
          "旧扩展题使用原几何代理，盲题只检查地坐状态，未把两者算入常见闭环表达。")
    table("旧任务全表面和无前缀","组别 复查片段 足深穿 手深穿 无前缀逐元素一致 最大差 原语义通过",
          ([LABELS[k],len(rows),sum(r["feet5"]>0 for r in rows),sum(r["hands5"]>0 for r in rows),
            str(bypass["equal"])+"/160",bypass["delta"],str(bypass["semantic"])+"/160"]
           for k in ROLES for rows in [list(z["ground_mesh"][k].values())] for bypass in [z["bypass"][k]]),
          "无前缀按原始顺序和批次，与冻结的原模型数组逐元素对比。语义通过数另列。")
    table("旧地坐回归的同口径手足网格","组别 总段数 旧任一深穿 新任一深穿 消失 新增 新手深穿 承接旧手低点 手最深在首帧 手第7帧起深穿",
          ([LABELS[k],c["after"]["n"],c["before"]["deep"],c["after"]["deep"],len(c["cleared"]),
            len(c["added"]),a["deep"],a["inherited"],a["at_zero"],a["late"]]
           for k in ROLES for c in [z["legacy"][k]] for a in [c["after"]["hands"]]),
          "对 R11 与 R13 各 2,112 段原始输出逐帧重算全身网格。同一编号只计一次。"
          "承接指输入的最后一帧手部已低于 −5 cm，仍按失败计。此表与从站姿进入的 1,856 段分开。")
    def action(k,key):
        items = [r for r in full[k]["rows"].values() if r["phase"]=="seated" and r["key"]==key]
        return ratio([sum(r["task"] for r in items),len(items)])
    table("常见闭环的中间表达","动作 R11A R13A R11B R13B",
          ([CN[key],*[action(k,key) for k in (ALL[2],ALL[4],ALL[3],ALL[5])]] for key in COMMON),
          "沿用原规则。进入地坐且在该段做出可判动作才计通过。样本量因链内动作安排不同，不能据此给动作排难度。")
    def arm_detail(k, key):
        rows = [r for r in full[k]["rows"].values() if r["phase"]=="seated" and r["key"]==key]
        check(rows and all(r["detail"] is not None for r in rows), "missing unilateral score")
        return [LABELS[k],CN[key],len(rows),sum(r["task"] for r in rows),sum(r["detail"] for r in rows),
                sum(r["task"] and r["detail"] for r in rows),sum(r["side_conflict"] for r in rows)]
    table("地坐时的单侧动作细节","组别 动作 段数 主判据 细节判据 两者都过 侧别冲突",
          (arm_detail(k,key) for key in ("wave_r","wave_l","point_r","point_l") for k in ROLES),
          "额外沿用 R10 的手腕轨迹指标。挥手需有完整横摆，检查幅度、横移占比和两次极值间隔。"
          "指向需稳定至少 18 帧且没有回缩后重复指向。细节判据不参与主表计分。")
    missed = []
    for k in ROLES:
        prev = full[k.replace("r13","r11")]["rows"]
        for phase in ("multi","seated"):
            cases = [x for x in full[k]["rows"].values() if x["phase"]==phase and
                     (x["task"] is False if phase=="seated" else x["task"]!=prev[x["id"]]["task"])]
            for x in cases:
                passed = lambda hit: "通过" if hit else "未过"
                missed.append([LABELS[k],x["id"],CN[x["key"]],passed(prev[x["id"]]["task"]),
                              passed(x["task"]),passed(x["posture"]),passed(x["performed"])])
    if missed:
        table("地坐未过与三轮判定变化","组别 段编号 表达 R11 R13 R13姿态 R13动作",
              missed,"重点看片页收录这些完整轨迹。编号尾部连字符之后为段序号，搜索时可省去。")
    block("speed","真实时延","同一张 RTX 4090，单流单样本、FP32、16 步、CFG 5、30 fps，200 槽 CUDA Graph。"
          "两轮分别启动新进程，每轮先预热，再测 80 对相同输入，其中 3 秒和 6 秒各 40 对。"
          "冷表示首次文本编码，热表示命中文本特征，均重新采样、导出并通过环回 HTTP 返回。")
    timing = {**load_json(prior()/"restart.json"), **d["restart"]}
    table("端到端耗时的 P50 / P95，单位毫秒","组别 启动轮次 热 冷 3秒热 6秒热 3秒冷 6秒冷 启动秒",
          ([LABELS[k],name,*[pair(t["stats"][key]) for key in
            ("0_hot","0_cold","90_hot","180_hot","90_cold","180_cold")],number(t["boot_s"])]
           for k in COMPARE for phase,name in (("before","首轮"),("after","重启"))
           for t in [timing[k][phase]]),
          "沿用原客户端计时口径。模型启动时间另列。R11 为冻结历史测量，对比包含不同运行时段的波动。")
    table("重启复现和计算路径","组别 重启同输出/80 200槽与参考最大差mm 16步图调用 训练步数",
          ([LABELS[k],timing[k]["equal"],fmt(max(timing[k][p]["parity_mm"] for p in ("before","after"))),
            "每条 16 次","0"] for k in ROLES),
          "正式请求禁用结果缓存。七组捕获图校验通过才启动正式请求。")
    return chapters

def tilt_chart(z):
    charts = []
    for col, name, unit in ((0,"躯干侧倾","°"),(2,"骨盆侧倾","°"),(4,"两肩高度差"," cm"),(5,"横向重心偏移"," cm")):
        vals = [z["balance"][r]["multi"]["bias"]["absolute"][2][col] for r in COMPARE]
        maximum = max(max(vals),1.e-5)
        rows = []
        for i, val in enumerate(vals):
            cls = "older" if i<2 else "newer"
            rows.append(f'<div class="bar {cls}"><span>{LABELS[COMPARE[i]]}</span>'
                        f'<span><i style="width:{val*100/maximum:.3f}%"></i></span>'
                        f'<b>{val:.2f}{unit}</b></div>')
        charts.append("<div><h3>"+name+"</h3>"+"".join(rows)+"</div>")
    return ('<div class="plots">'+"".join(charts)+'</div>'
            '<p>三轮站姿的分段偏斜 P95。每图独立标尺，灰色为 R11，深绿为 R13。角度、距离和原始读数见下表。</p>')


def report(d, z, volumes):
    content = tables(d,z)
    check(len(volumes["pages"])==17, "missing viewers")
    v = d["roles"]

    def both(get):
        return counts(get(v[k]) for k in ROLES)

    facts = [
        ("下降与起立均通过",both(lambda s:s["chains"]["cycle"]["technical"]),"每组 256 条闭环，含接缝与硬指标"),
        ("常见表达闭环全对",both(lambda s:s["chains"]["cycle"]["clean"][0]),"每组 128 条，含动作要求"),
        ("站姿三段全对",both(lambda s:s["chains"]["multi"]["task"][0]),"每组 64 条常见链"),
        ("肩速超过 1,000°/s",both(lambda s:s["all"]["warning"]["shoulder_any"]),"每组 1,856 段，含历史接缝")]
    lead = ("历史骨盆倾角被持续固定，是站姿歪斜的主要来源。改用重力方向和双足中心回正后，"
            "两组都完成了站到地坐、保持表达、起立的支撑切换。"
            "常见动作仍有摇头和指向未过，B 组站姿三轮比上一版少通过一条。下文按 A / B 分开报告。")
    notes = ["# Round 13 · 站姿回正与站坐动起",lead,"清单 SHA-256  `"+d["plan"]+"`"]
    nav,body = [],[]
    for part in content:
        nav.append('<a href="#'+part["id"]+'">'+escape(part["title"])+'</a>')
        body.append('<section id="'+part["id"]+'"><h2>'+escape(part["title"])+'</h2><p>'+escape(part["text"])+'</p>')
        if part["id"]=="balance":
            body.append(tilt_chart(z))
        notes.extend(["## "+part["title"],part["text"]])
        for t in part["tables"]:
            def cells(values):
                return "| "+" | ".join(values)+" |"
            notes += ["### "+t["title"],"\n".join([cells(t["columns"]),cells(["---"]*len(t["columns"])),
                                                     *[cells(r) for r in t["rows"]]]),t["note"]]
            body.append('<h3>'+escape(t["title"])+'</h3><div class="wide"><table><thead><tr>'+
                        "".join("<th>"+escape(n)+"</th>" for n in t["columns"])+"</tr></thead><tbody>")
            for values in t["rows"]:
                mark=' class="now"' if values[0].startswith("R13") else ''
                body.append("<tr"+mark+">"+"".join("<td>"+escape(q)+"</td>" for q in values)+"</tr>")
            body.append("</tbody></table></div>")
            if t["note"]:
                body.append("<p>"+escape(t["note"])+"</p>")
        body.append("</section>")
    nav.append('<a href="#files">视频分卷</a>')
    links = "".join('<a href="'+f["file"]+'">'+label+" · "+str(len(f["groups"]))+" 组</a>"
                    for label,f in volumes["pages"].items())
    cards = "".join("<article>"+heading+"<strong>"+value+
                    "</strong><small>"+note+"</small></article>" for i,(heading,value,note) in enumerate(facts))
    source = TEMPLATE.read_text(encoding="utf-8")
    for key,text in dict(NAV="".join(nav),LEAD=lead,CARDS=cards,CONTENT="\n".join(body),FILES=links,
                         DIGEST=d["plan"]).items():
        field="%%"+key+"%%"
        check(source.count(field)==1,"invalid report template")
        source=source.replace(field,text)
    return {"Round13_Report.html":source,"Round13_Notes.md":"\n\n".join(q for q in notes if q)+"\n"}


def run(verify):
    p = root()
    inputs = {}

    def evidence(f):
        inputs[f] = sha256(p/f)
        return load_json(p/f)

    d, books, full, stability = map(evidence, ("summary.json","volumes.json","ledger.json","stability.json"))
    check(d["method"]==code("ledger") and d["records"]==inputs["ledger.json"] and
          books["method"]==code("package") and books["data"]==inputs["summary.json"] and
          d["sheet"]==sha256(p/"cases.csv") and d["restart"]==evidence("restart.json") and
          stability["method"]==code("stability") and set(stability["roles"])==set(COMPARE),
          "changed inputs")
    z = dict(ledger=full, stability=stability["roles"], balance={}, probe={}, repeat={}, ablation={},
             ground={}, ground_mesh={}, bypass={})
    z["mild"], z["spot"], z["gaps"] = {}, {}, {}
    for k in COMPARE:
        base = p if k in ROLES else prior()
        f = base/("mesh_"+k+".npz")
        inputs["curves:"+k] = sha256(f)
        check(load_json(f.with_suffix(".json"))["sha"] == inputs["curves:"+k], "changed height traces")
        curves = read_npz(f)
        z["mild"][k] = clearance(curves, full[k]["rows"])
        z["gaps"][k] = air_gaps(curves, full[k])
        folder = base/"http"/k
        cid = "C14_0_1_3-3"
        row = load_json(folder/"responses.json")["rows"][cid]
        curve = shoulder_curve(motion(folder,cid,row))
        inputs["spot:"+k] = row["sha"]
        case = full[k]["rows"][cid]
        check(abs(curve[1:].max()-case["peak"])<1.e-4 and
              int(curve[1:].argmax())+1==case["peak_frame"], "shoulder frame drift")
        z["spot"][k] = curve
    for k in ALL:
        b = evidence("balance_"+k+".json")
        check(b["code"]==code("attitude","stance") and len(b["rows"])==1088
              and len(full[k]["rows"])==1856, "incorrect scope")
        z["balance"][k] = b["groups"]
    for k in COMPARE[:2]:
        t = evidence("probe_"+k+".json")
        check(t["code"]==code("attitude","stance") and
              all(g["all"]["n"]==128 for g in t["groups"].values()), "wrong probe")
        z["probe"][k] = t["groups"]
    for k in ROLES:
        a, u, g, m = [evidence(x+"_"+k+".json") for x in ("ablation","repeat","floor","floor_mesh")]
        check(a["method"]==code("components") and len(a["logs"])==256 and len(a["clean"])==6 and
              u["method"]==code("repeat") and sum(x["n"] for x in u["groups"].values())==256 and
              g["method"]==code("floor","audit") and m["methods"]==code("surface","body") and
              len(g["rows"])==2112 and set(g["rows"])==set(m["cases"]) and
              m["source"]==sha256(p/"restart"/k/"responses.json") and
              g["source"]==sha256(p/"restart"/k/"complete.json"), "unmatched supplemental runs")
        z["ablation"][k], z["repeat"][k] = a, u["groups"]
        z["ground"][k], z["ground_mesh"][k] = g["groups"], m["cases"]
        ref = evidence("legacy_"+k+".json")
        check(ref["method"]==code("floor_mesh") and ref["revision"]==inputs["floor_mesh_"+k+".json"]
              and set(ref["rows"])==set(m["cases"]), "different legacy comparison")
        z.setdefault("legacy",{})[k] = ref["groups"]["all"]
        seed = k.split("_")[1]
        bypass = evidence("bypass/"+seed+"/summary.json")
        check(bypass["seed"]==int(seed) and bypass["code"]==code(
              "paths","worker","entry","body","balance","route","transfer","field","client")
              and bypass["n"]==len(bypass["results"])==160, "wrong bypass")
        z["bypass"][k] = bypass
    inputs["parent:restart.json"] = sha256(prior()/"restart.json")
    files = {}
    for name,content in report(d,z,books).items():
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
