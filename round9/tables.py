"""Single source for the review tables. Exclude training/dev estimates from acceptance."""
from pathlib import Path
from round1.codec import check,sha256
from round3.protocol import load_json
from .data import root
from .measures import ROLES,source

HEAD=["指标","R6 A","R6 B","R8 A","R8 B","R9 A","R9 B"]
LABELS={"clap":"拍手","swap_clap":"拍手 · 换时长","salute":"敬礼","palms":"合掌","drink":"喝水","wipe":"擦汗"}
ACTIONS={"wave_r":"挥右手","wave_l":"挥左手","point_r":"右指","point_l":"左指",
         "nod":"点头","shake":"摇头","clap":"拍手","open":"展开双臂","arms":"抱臂","shrug":"耸肩"}


def f(x,n=2):
    return "—" if x is None else f"{x:.{n}f}"


def pair(x,y):
    return f"{x} / {y}"


def band(c):
    return f'{c["pp"]:+.2f}  [{c["ci"][0]:+.2f}, {c["ci"][1]:+.2f}]'


def result(group,tag,view="normalized"):
    return group[tag][view]


def action(g,tag,key,view="normalized"):
    return result(g,tag,view)["by_action"][key]["passed"]


def record(role,row):
    n=root()
    path=n/"contact"/(role+".json")
    surf=load_json(path)
    extra=load_json(n/"breakdown"/(role+".json"))
    groups=row["groups"]
    for tag,t in groups.items():
        check(sha256(source(role,tag))==t["sha256"]==extra["groups"][tag]["source"],"stale scores")
    for key in LABELS:
        tag="primary" if key=="clap" else "swap" if key=="swap_clap" else "novel"
        check(surf["results"][key]["source"]==groups[tag]["sha256"],"stale contacts")
    return dict(groups=groups,bypass=row["bypass"],surf=surf["results"],
                details={k:v["info"] for k,v in extra["groups"].items()},fixed=extra["unchanged"])


def primary(k):
    g=k["groups"]
    a,b=[result(g,t) for t in ("primary","swap")]
    alt=result(g,"novel")
    stress=result(g,"stability")["stress"]
    c=result(g,"turns")["chains"]
    return {
        "额外单侧 / 256":result(g,"crossed")["passed"],
        "额外单侧 · 显示 / 256":result(g,"crossed","native")["passed"],
        "2.5 秒先挥后起 / 128":stress["chains"],
        "2.5 秒先挥后起 · 显示 / 128":result(g,"stability","native")["stress"]["chains"],
        "换时长单侧 / 80":b["side"],
        "原时长单侧 / 80":a["side"],
        "原时长表达 / 200":a["expression"],
        "原时长表达 · 显示 / 200":result(g,"primary","native")["expression"],
        "换时长表达 / 200":b["expression"],
        "换时长表达 · 显示 / 200":result(g,"swap","native")["expression"],
        "摇头 / 20":action(g,"primary","shake"),
        "点头 / 20":action(g,"primary","nod"),
        "敬礼 · 参考 / 32":action(g,"novel","salute"),
        "敬礼 · 显示 / 32":action(g,"novel","salute","native"),
        "扩展动作 / 192":alt["passed"],
        "剔除敬礼 / 160":alt["exclude_salute"],
        "扩展动作 · 显示 / 192":result(g,"novel","native")["passed"],
        "先起后挥 / 16":c["0"]["ok"],
        "先挥后起 / 16":c["1"]["ok"],
        "点头、拍手、起立 / 16":c["2"]["ok"],
        "多轮整链 / 48":c["ok"],
    }


def protection(k):
    g=k["groups"]
    a,b=[result(g,t) for t in ("primary","swap")]
    st=result(g,"stability")["stress"]
    u,w=g["primary"],g["swap"]
    x,y=u["absolute"],w["absolute"]
    v=g["turns"]["standing"]["values"]
    return {
        "无前缀逐元素复现 / 160":k["bypass"]["equal"],
        "无前缀语义 / 160":k["bypass"]["semantic"],
        "地坐静止 / 200":pair(a["hold"]["passed"],b["hold"]["passed"]),
        "完整起立 / 200":pair(a["rise"]["passed"],b["rise"]["passed"]),
        "接缝 / 600":pair(a["seams"],b["seams"]),
        "起立腕心 < −5 cm / 200":pair(x["wrist"],y["wrist"]),
        "起立 > 740°/s / 200":pair(x["fast"],y["fast"]),
        "起立最大关节角速 °/s":pair(f(a["rise"]["speed"][2],1),f(b["rise"]["speed"][2],1)),
        "表达 > 740°/s / 200":pair(a["express"]["fast"],b["express"]["fast"]),
        "起立转向 > 90° / 200":pair(x["over90"],y["over90"]),
        "足底 < −5 cm / 81,000 帧":pair(u["mesh"]["feet5"],w["mesh"]["feet5"]),
        "掌指 < −5 cm / 81,000 帧":pair(u["mesh"]["hands5"],w["mesh"]["hands5"]),
        "掌指深穿 · 前 6 帧":pair(x["hand_entry"],y["hand_entry"]),
        "掌指深穿 · 第 7 帧起":pair(x["hand_later"],y["hand_later"]),
        "掌指 < −10 cm":pair(x["hand10"],y["hand10"]),
        "多轮接缝 / 112":result(g,"turns")["seams"],
        "多轮起立转向 > 90° / 48":g["turns"]["absolute"]["over90"],
        "压力起立转向 > 90° / 128":st["yaw90"],
        "压力起立 / 128":st["rise"],
        "压力接缝 / 256":st["joins"],
        "站姿髋部摆幅 cm":f(v["hip_cm"][0]),
        "站姿胸部相对髋部 cm":f(v["trunk_cm"][0]),
        "站姿右腕相对肩部 cm":f(v["wrist_cm"][0]),
        "站姿足部位移 cm":f(v["foot_cm"][0],3),
        "近地足速 P95 中位数 cm/s":f(v["low_speed_cm_s"][0]),
    }


def brief(k):
    g=k["groups"]
    out={}
    for action_key,name in ACTIONS.items():
        out[name+" · 原 / 换，各 20"]=pair(*[action(g,tag,action_key) for tag in ("primary","swap")])
    for action_key,name in list(ACTIONS.items())[:4]:
        out[name+" · 额外 / 64"]=action(g,"crossed",action_key)
    for key,title in (("wave","挥手"),("point","指向")):
        for n in (90,180):
            v=k["details"]["crossed"][key+"_"+str(n)]
            check(v["n"]==64,"duration count")
            out["额外"+title+" · "+str(n//30)+" 秒 / 64"]=v["passed"]
    st=result(g,"stability")["stress"]
    v=k["details"]["stability"]["wave_75"]
    out["短挥手 / 128"]=st["wave"]
    out["短挥手宽度 cm"]=f(v["width"][1])
    out["8 条全过的噪声 / 16"]=st["all8"]
    out["8 条全失的噪声 / 16"]=st["none"]
    return out


def movement(k):
    g=k["groups"]
    out={}
    for tag,label in (("primary","原"),("swap","换")):
        a=result(g,tag)["cadence"]
        b=result(g,tag,"native")["cadence"]
        out[label+" · 至少两次闭合 / 20"]=pair(a["repeat"],b["repeat"])
        for field,title in (("intervals_s","间隔 s"),("excursion_cm","开合 cm")):
            def val(d):
                return f(d[field][1],3 if field=="intervals_s" else 2) if d[field] else "—"
            out[label+" · "+title]=pair(val(a),val(b))
    for key,name in (("salute","敬礼"),("drink","喝水"),("wipe","擦汗"),("palms","合掌"),
                     ("diagonal","斜指"),("overhead","高举双手")):
        out[name+"通过，各 32"]=pair(action(g,"novel",key),action(g,"novel",key,"native"))
    for key,name in (("shake","摇头"),("nod","点头")):
        d=k["details"]["primary"]["normalized_"+key]
        out[name+" · 俯仰 / 偏航 °"]=pair(f(d["pitch"][1],1),f(d["yaw"][1],1))
    out["敬礼 · 显示腕头距离 cm"]=f(k["details"]["novel"]["native_salute"]["near_cm"][1])
    for a,name in (("salute","敬礼"),("drink","喝水"),("wipe","擦汗")):
        obs=k["surf"][a]["measures"]
        out[name+" · 腕幅 / 二阶差分 cm"]=pair(f(obs["wrist_cm"][0],1),f(obs["jitter_cm"][0]))
        out[name+" · 臂腕角速峰值 °/s"]=f(obs["hand_peak"][2],1)
    return out


def impact(k):
    out={}
    for key,title in LABELS.items():
        v=k["surf"][key]["stats"]
        out[title+" · 窗口相交 / "+str(v["n"])]=v["cases"]
        out[title+" · 窗口相交帧 / 抽查帧"]=pair(v["frames"],v["total"])
        if key in ("clap","salute"):
            out[title+" · 固定 R8 帧相交片段"]=v["paired"]
        out[title+" · 全段相交 / "+str(v["n"])]=v["any_hit"]
        out[title+" · 相交帧 / "+format(v["tested"],",")]=v["hit_frames"]
        if key!="palms":out[title+" · 近距 cm"]=f(v["gap_cm"])
    return out


def combine(label,head,rows,note):
    check(all(len(x)==len(head) for x in rows),"field width")
    return dict(title=label,head=head,rows=rows,note=note)


def six(label,values,mapper,note):
    columns=[mapper(v) for v in values]
    check(all(list(v)==list(columns[0]) for v in columns),"unaligned observations")
    return combine(label,HEAD,[[name,*[v[name] for v in columns]] for name in columns[0]],note)


def latency(perf):
    times=[]
    delta=[]
    for s,info in perf["runs"].items():
        for run,desc in (("first","首轮"),("repeat","重启")):
            d=info["delta"][run]["0"]
            for v in (8,9):
                row=info["stats"]["r"+str(v)+"_"+s]
                def get(key):
                    return " / ".join(f(x) for x in row[run][key]["latency_ms"])
                times.append(["R"+str(v)+(" A" if s=="20261213" else " B"),desc,
                    get("0_hot"),get("0_cold"),get("90_hot"),get("180_hot"),
                    get("90_cold"),get("180_cold"),row["hash_matches"]])
            def effect(i):
                return f'{d["median"][i]:+.2f}  [{d["ci"][i][0]:+.2f}, {d["ci"][i][1]:+.2f}]'
            delta.append([("A" if s=="20261213" else "B"),desc,effect(1),effect(0)])
    return [
      combine("单路服务时延",["模型","顺序","热 ms","冷 ms","3 秒热","6 秒热","3 秒冷","6 秒冷","重启一致 / 80"],times,
         "各列为 P50 / P95，单位毫秒。每进程 80 对相邻请求，3 秒、6 秒各 40 对。冷热指文本缓存，均已预热推理图并关闭响应缓存。最后一列为重启后运动哈希一致数。"),
      combine("同题时延差",["组别","顺序","热配对中位差 ms","冷配对中位差 ms"],delta,
         "R9 减 R8。首轮 R8 在前，重启轮 R9 在前。每轮按 80 道题配对，重采样 5,000 次。方括号为经验 95% 区间。")]


def side_sensitivity(rows,old,new):
    """There are four side-source groups. Use omission ranges, not an 8-group interval."""
    from collections import Counter
    values=Counter()
    sizes=Counter()
    gain=loss=0
    for r in rows:
        if not r["action"].endswith(("_l","_r")):continue
        g,k=r["group"],r["case_id"]
        d=int(new[k]["continuous_success"])-int(old[k]["continuous_success"])
        gain+=int(d>0)
        loss+=int(d<0)
        values[g]+=d
        sizes[g]+=1
    check(len(sizes)==4 and set(sizes.values())=={20},"side source structure")
    loo=[100.*(gain-loss-values[k])/60. for k in sizes]
    return dict(gain=gain,loss=loss,pp=100.*(gain-loss)/80.,low=min(loo),high=max(loo))


def omit(role,rows):
    from .measures import archive
    current=archive(role,"swap")["scores"]["normalized"]
    def relative(old):
        v=side_sensitivity(rows,archive(old+role[2:],"swap")["scores"]["normalized"],current)
        return f'{v["pp"]:+.2f}  ({v["low"]:+.2f} 至 {v["high"]:+.2f})',pair(v["gain"],v["loss"])
    prev,counts=relative("r8")
    return ["换时长单侧 "+("A" if role.endswith("13") else "B"),prev,relative("r6")[0],counts]


def compare(changes):
    from .bridge import roster
    rows=roster()['swap']
    lst=[]
    for role,s in changes.items():
        for tag,label in (("primary","地坐表达"),("swap","换时长"),("crossed","额外单侧"),("stability","短链")):
            def interval(v):
                d=s[v][tag]
                return band(d if tag=="stability" else d["uncertainty"])
            a=s["r8"][tag]
            u=a.get("expression",a.get("overall"))
            lst.append([label+" "+("A" if role.endswith("13") else "B"),interval("r8"),interval("r6"),
                        pair(u["gain"],u["loss"]) if u else "见噪声分布"])
        lst.append(omit(role,rows))
    return combine("同题变化与不确定性",["样本","相对 R8 百分点","相对 R6 百分点","对 R8 新过 / 新失"],lst,
         "表达与额外单侧按 8 个来源组配对，短链按 16 组噪声配对。每次按整组重采样，共 5,000 次。换时长单侧仅覆盖 4 组，圆括号为逐组留一后的变化范围。小样本区间仅描述当前题集，不能代替新演员盲测。")


def side_effect():
    rows=[]
    for s in ("20261213","20261214"):
        path=root()/"terminal"/(s+".json")
        data=load_json(path)
        check(data["model"]==load_json(root()/"selection.json")["models"][s] and len(data["cases"])==976
              and data["lock"]==sha256(root()/"selection.json"),"stale terminal analysis")
        for name,title in [("primary","原时长"),("swap","换时长"),("novel","扩展"),
                           ("crossed","额外单侧"),("stability","短挥手"),
                           ("primary_clap","拍手"),("novel_salute","敬礼"),
                           ("novel_wipe","擦汗"),("novel_drink","喝水")]:
            m=data["stats"][name]
            a,b=m["before"],m["after"]
            def effect(k):
                return f"{a[k]} → {b[k]}"
            rows.append([("A " if s.endswith("13") else "B ")+title,m["n"],m["unchanged"],
                effect("passed"),effect("display"),effect("intersection") if name in ("primary_clap","novel_salute") else "—",
                f(m["wrist_cm"][1]),f(m["any_joint"][1],1),f(m["any_joint"][2],1)])
    return combine("末步修正的单独影响",["离线复查","样本","全等","参考通过","显示通过","窗口相交","腕移 P95 cm","角差 P95 °","最大 °"],rows,
        "每组 976 条独立批处理。每条只有一次 16 步生成，读取同一末步状态，先比较仅有原掌指地面约束的结果，再看加入手手、手头修正的结果。"
        "拍手和敬礼等行是上表中原时长、扩展题的子集。角差取每段肩、肘、腕局部旋转最大测地角差。该诊断不参与选模，分数与单路 HTTP 分列。")


def study():
    p=root()
    plan=load_json(p/"selection.json")
    audit=load_json(p/"crop_audit.json")
    sections=[]
    crops=[]
    for target,k in (("挥右手","wave_r"),("挥左手","wave_l"),("拍手","clap")):
        for n in (75,90):
            a,b=[audit["results"][v+"_"+k+"_"+str(n)] for v in ("old","new")]
            def pct(d,mode):
                return f(100*d[mode])+"%"
            crops.append([target,n,a["eligible"],pct(a,"uniform"),pct(a,"weighted"),b["eligible"],
                          pct(b,"uniform"),pct(b,"weighted")])
    sections.append(combine("训练窗口回查",["局部表达","帧数","旧来源","均匀","加权","新来源","均匀","加权"],crops,
        "只看长度足够的真人素材。对每个来源穷举所有合法起点，计算命中概率后按来源等权平均。新录入为独立来源，短片可选起点很少。"))
    stages=[]
    for k in ("s800","guard","mid"):
        a=plan["candidates"][k]
        q=a["study"]
        stages.append([k+(" ✓" if k==plan["stage"] else ""),q["passed"],q["short"],q["side"],q["repeat"],
               q["shake"],q["nod"],a["display"]["salute"],q["seams"],f(a["value"])])
    sections.append(combine("开发侧选型",["阶段","总计 / 528","短挥 / 32","单侧 / 192","重复拍手 / 48",
        "摇头 / 48","点头 / 48","显示敬礼 / 48","接缝 / 528","开发分"],stages,
        "两组统一选型。只使用与正式题隔离的两条训练侧历史，短挥手包含左右手。阶段间共用末步修正。开发分只用于合格阶段内排序。"))
    train=[]
    for s in ("20261213","20261214"):
        for folder in ("train","guard"):
            m=load_json(p/folder/s/"verified.json")
            counts=m["families"]
            train.append([("A" if s.endswith("13") else "B"),folder,m["steps"],m["batch"],f(m["lr"],6),
                *[counts[a] for a in ("short","real","paired","diverse")],f(m["seconds"],1)])
    sections.append(combine("训练抽样",["模型","阶段","更新","批量","峰值学习率","新增真人","原真人","配对教师","开放教师","耗时 s"],train,
        "各列按实际抽样位置计。新增真人共 18 个原始序列、13 位演员、1,748 帧。教师和同源裁剪不计为新增真实来源。"))
    return sections


def build():
    p=root()
    main=load_json(p/"comparison.json")
    perf=load_json(p/"performance.json")
    check(main["selection"]==sha256(p/"selection.json"),"changed selection")
    values=[record(r,main["roles"][r]) for r in ROLES]
    data=[
      six("同题动作表现",values,primary,
          "默认采用参考骨架的连续成功数。显示列使用实际导出的骨长重建。R6 两列是既有对照，不能按两个独立重复累加。每个版本均按同一历史、提示、长度和噪声配对。"),
      compare(main["changes"]),
      six("换时长、换说法和短挥手",values,brief,
          "原时长与换时长共用题号。额外交叉题包含 8 组历史、4 个单侧动作、2 组措辞、2 个时长、2 个噪声。短挥手宽度为抬手区间横向位置分位差的样本中位数。"),
      six("保持、转场和接缝",values,protection,
          "成对数值为原时长 / 换时长。掌指深穿按未来帧低于 −5 cm 计，前六帧仍在总数内。站姿用先起后挥的 16 条序列，报告水平面最大位移的样本中位数，仅用于检查松弛度。"),
      six("拍手节奏与近脸动作",values,movement,
          "成对的通过数、间隔和开合为参考 / 显示。开合和间隔先取每段相邻腕距低谷之间的中位数，再对片段取中位数。初次靠近与最终放下均不计入开合。腕幅以同侧肩为原点，二阶差分取段内 P95 再取中位数。"),
      six("手部表面相交",values,impact,
          "按显示网格做三角面相交检测。窗口采用各自腕距低谷或连续最接近的 7 帧，固定帧复用同组 R8 的窗口。全段含所有未来帧。拍手近距取第二小的闭合顶点距，近脸动作取连续 7 帧最大顶点距的最小值，均报片段中位数。合掌以全段为准。"),
      *latency(perf),side_effect(),*study()]
    return data,values
