"""Acceptance tables. Review selections and training diagnostics do not contribute scores."""
from pathlib import Path
import numpy as np
from round1.codec import check, sha256
from round3.protocol import load_json
from round9.tables import primary, protection, movement, impact, brief, LABELS, combine, f
from .data import root
from .direction import show, training_angles
from .onset import records as shoulder_data
from .measures import ROLES, source

HEAD = ["指标"] + [f"R{v} {s}" for v in (6,8,9,10) for s in "AB"]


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
    file=n/"observed"/(role+".json")
    measures=load_json(file)
    check(measures["metric"]==sha256(Path(__file__).with_name("metrics.py")),"changed wrist logic")
    examples={k:[x for x in d["cases"].values()] for k,d in measures["items"].items()}
    return dict(direction=show(role),onset=shoulder_data()[role]["stats"],groups=groups,bypass=row["bypass"],surf=surf["results"],cases=examples,
                details={k:v["info"] for k,v in extra["groups"].items()},fixed=extra["unchanged"])


def grid(label,values,mapper,note):
    columns=[mapper(v) for v in values]
    check(all(list(v)==list(columns[0]) for v in columns),"unaligned observations")
    return combine(label,HEAD,[[name,*[v[name] for v in columns]] for name in columns[0]],note)


def latency(perf):
    times=[]
    delta=[]
    for s,info in perf["runs"].items():
        for run,desc in (("first","首轮"),("repeat","重启")):
            d=info["delta"][run]["0"]
            for v in (9,10):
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
         "R10 减 R9。首轮 R9 在前，重启轮 R10 在前。每轮按 80 道题配对，重采样 5,000 次。方括号为经验 95% 区间。")]



def detailed(k):
    stats=k["obs"]
    out={}
    for tag,label in (("crossed","额外"),("swap","换时长"),("primary","原时长")):
        for kind,name in (("wave","挥手"),("point","指向")):
            v=stats[tag][kind]
            for field,desc in (("score","参考"),("display","显示"),("joint","显示与轨迹同时达标")):
                out[label+name+" · "+desc+" / "+str(v["n"])]=v[field]
    return out


def by_side(cases, task):
    """Describe the existing extra set without changing the score or selection."""
    out={}
    for n in (90,180):
        for side, hand in (("l","左"),("r","右")):
            rows=[x for x in cases if x["length"]==n and x["task"]==task+"_"+side]
            check(len(rows)==32,"unpaired duration or side")
            label=f"额外 · {n//30} 秒{hand}手"
            if task=="wave":
                out[label+"完整横摆 / 32"]=sum(r["full"] for r in rows)
                out[label+"单程超过 35 帧 / 32"]=sum(r["half"]>35 for r in rows)
                out[label+"单程时长 s"]=f(np.median([r["half"] for r in rows])/30)
                out[label+"侧向占比 %"]=f(100.*np.median([r["lateral"] for r in rows]),1)
            else:
                out[label+"重复风险 / 32"]=sum(r["repeated"] for r in rows)
    return out


def speeds(k,task):
    s=k["onset"][task]
    return {"双肩角速峰值 P50 / P95 / 最大 °/s":" / ".join(f(v,1) for v in s["peak"]),
            "峰值超过 1,000°/s 的片段 / 128":s["high"],
            "其中峰值在前 15 帧 / 128":s["early"],
            "峰值时同侧腕单帧位移最大 cm":f(s["max_step"],1)}


def wave(k):
    out={}
    for tag,title in (("stability","短挥"),("crossed","额外"),("swap","换时长"),("primary","原时长")):
        v=k["obs"][tag]["wave"]
        out[title+" · 完整横摆 / "+str(v["n"])]=v["full"]
        out[title+" · 横向宽度 cm"]=f(v["width_cm"],1)
        out[title+" · 单程幅度 cm"]=f(v["sweep_cm"],1)
        out[title+" · 单程时长 s"]=f(v["half"]/30)
        out[title+" · 举手时长 s"]=f(v["raised"]/30)
        out[title+" · 明显转向数"]=f(v["turns"],1)
        out[title+" · 高频能量 %"]=f(v["high_pct"])
        if tag in ("stability","crossed"):
            for cm in (30,40):
                out[title+f" · 横摆达标且宽 ≥ {cm} cm / 128"]=sum(
                    bool(r["full"]) and r["width"]>=cm*.01 for r in k["cases"][tag] if "full" in r)
    out.update(by_side(k["cases"]["crossed"],"wave"))
    out.update(speeds(k,"wave"))
    return out


def point(k):
    out={}
    for tag,title in (("crossed","额外"),("swap","换时长"),("primary","原时长")):
        v=k["obs"][tag]["point"]
        unit=" / "+str(v["n"])
        for fkey,label in (("reached","到位"),("repeated","重复风险 ↓"),("single","单次稳持")):
            out[title+" · "+label+unit]=v[fkey]
        out[title+" · 稳持时长 s"]=f(v["hold"]/30)
        points=[r for r in k["cases"][tag] if "repeated" in r]
        for scale in (.8,1.,1.2):
            hits=sum(any(a>=scale*limit for a,limit in [(r["retreat"],.115),(r["dip"],.15),
                     (r["retract"],.10)]) for r in points)
            if scale==1.:
                check(hits==v["repeated"],"inconsistent return count")
            elif tag=="crossed":
                out[title+" · 重复阈值 ×"+f(scale,1)+unit]=hits
        for n in (90,180):
            a=k["obs"][tag]["point_"+str(n)]
            out[title+" · "+str(n//30)+" 秒重复风险 / "+str(a["n"])]=a["repeated"]
    out.update(by_side(k["cases"]["crossed"],"point"))
    out.update(speeds(k,"point"))
    return out


def band(delta):
    a,b=delta["interval_pp"]
    return f'{delta["delta_pp"]:+.1f} [{a:+.1f}, {b:+.1f}]'


def effects(stats):
    values=[]
    for model in (9,8,6):
        for role,label in zip(ROLES[-2:],("A","B"),strict=True):
            d=stats[role]["r"+str(model)+"_"+role.split("_")[1]]
            for k,name in (("crossed","额外"),("swap","换时长")):
                w,p=d[k]["wave"],d[k]["point"]
                values.append([label+" 对 R"+str(model),name,w["full"]["clusters"],
                   band(w["score"]),band(w["full"]),band(p["score"]),band(p["single"]),band(p["repeated"])])
            a=d["stability"]["wave"]
            values.append([label+" 对 R"+str(model),"短挥",a["score"]["clusters"],
                           band(a["score"]),band(a["full"]),"—","—","—"])
    return combine("同题变化与不确定性",
         ["R10","题组","簇数","挥手参考","完整横摆","指向参考","单次稳持","重复风险 ↓"],values,
         "R10 减对照，单位为百分点，括号内为配对 95% 区间。按来源组重抽 10,000 次，短挥按 16 个噪声种子重抽。"
         "短挥列只看起立前的挥手段。每个训练种子单独计算，未覆盖训练间全部变异，区间跨零时方向仍不确定。")


def components():
    import json
    import numpy as np
    times=[]
    for v in ROLES[4:]:
        prefix,key=v.split("_")
        for folder,label in (("http" if prefix=="r10" else "fresh","首轮"),("restart","重启")):
            d=root()/folder/v
            path=d/"timing.jsonl"
            check(load_json(d/"summary.json")["timing"]==sha256(path),"timing data changed")
            rows=[json.loads(q) for q in path.read_text().splitlines()]
            hot=[(r["meta"],r["ms"]) for r in rows if r["hit"]]
            check(len(hot)==80,"incomplete timing data")
            values=[]
            for m,ms in hot:
                text,forward,decode,worker=[m[k]*1000. for k in
                    ("text_encode_s","inference_s","generate_decode_s","worker_total_s")]
                values.append([text,forward,decode-forward,worker-text-decode,ms-worker,ms])
            check(np.isfinite(values).all(),"non-finite latency")
            times.append([prefix.upper()+(" A" if key.endswith("13") else " B"),
                         label,*[f(n) for n in np.median(values,axis=0)]])
    return combine("热请求的耗时分布",["模型","顺序","文本准备","条件与推理","解码与几何","进程内其余","请求其余","端到端"],
                times,"单位为毫秒，各列是 80 个热请求的独立中位数，分项中位数不要求加总相等。"
                "推理含条件构造和 16 步采样，解码含网格和导出几何。请求其余含进程通信、服务封装及回环传输。")


def development():
    p=root()
    items=[]
    choice=load_json(p/"selection.json")
    for key,v in choice["candidates"].items():
        a=v["summary"]["study"]
        items.append([key+(" · 选定" if key==choice["stage"] else ""),
              a["passed"], v["arcs"], v["single"], v["repeated"], v["short"],
              a["repeat"], v["display_salute"], v["contact_risk"], "是" if v["screened"] else "否"])
    exp=load_json(p/"exposure.json")["records"]
    batches=[]
    for tag,row in exp.items():
        w=row["types"]["wave"]
        batches.append([tag.split("_")[0]+(" A" if tag.endswith("13") else " B"), row["updates"],
             f'{row["examples"]:,}',row["retained"],f'{row["frames"]:,}',f'{row["features"]:,}',
             w["n"], f'{100*w["max_share"]:.2f}%', f'{100*w["actor_share"]:.2f}%'])
    table=[]
    data=load_json(p/"bank.json")
    angles=training_angles()
    for key,name in (("wave","挥手"),("point","指向"),("clap","拍手"),("salute","敬礼"),("all","全部真实素材")):
        r=data["breakdown"][key]
        table.append([name,r["groups"],r["actors"],f(r["frames"]/30.,1),*[r["counts"].get(g,0)
                       for g in ("r8","retained","new")]])
    return [
        combine("真实数据与新增来源",["类型","来源","演员标识","总时长 s","来自 R8","续用 R9 素材","新增"],
           table,"同源只计一次，不含镜像和旧教师输出。时长按真实原段计。演员标识只能校验各库提供的身份，不能排除跨库匿名同人。"
           "保留 R9 素材不涉及 R9 权重。实际训练再按有效上肢通道筛选。"
           f"在训练参考骨架中统一左右方向后，{angles['n']} 个原始单侧指向仅 {angles['high']} 个符合斜向上指几何，"
           f"标注中明确包含斜上或抬高词的有 {angles['upward']} 个。该分布只能提示潜在偏差。"),
        combine("抽样日志回放",["阶段","更新","选样次数","来源","训练帧次","有效标量","挥手次数","最高单来源占比","最高单演员占比"],
           batches,"末两列在挥手样本内计算。每批 44 条，其中挥手 12 条。镜像仍计入同一来源，帧次可含重复抽取。"),
        combine("开发题与共同选档",["阶段","总分 /528","横摆 /96","稳持 /96","重复 /96","短挥 /32","多拍 /48","敬礼显示 /48","相交 /96","入选范围"],
           items,"两个训练种子在训练侧共同选一档，正式题开始前冻结。入选先检查基本动作、接缝、重复拍手、显示敬礼和几何，再做均衡排序。"
           "这些数字不能计入正式验收。")]


def build():
    p=root()
    compare=load_json(p/"comparison.json")
    obs=load_json(p/"observations.json")
    perf=load_json(p/"performance.json")
    check(compare["selection"]==sha256(p/"selection.json"),"selection changed")
    values=[dict(record(v,compare["roles"][v]),obs=obs["by_role"][v]) for v in ROLES]
    real=load_json(p/"pilot_real.json")["aggregate"]["wave"]
    onset_note=("末四行是额外单侧题的事后诊断。用显示骨架原始局部旋转，逐段取双肩相邻生成帧的角速最大值，不跨历史接缝。"
                "1,000°/s 仅用于定位突变，未计入成功率，不能用作机器人限速。")
    tables=[
      grid("挥手与指向分别计分",values,detailed,
           "每个单元格为通过数。参考沿用历史规则，显示按导出的原生人体复算。联合列同时要求显示通过和对应的横摆或单次稳持达标。"),
      grid("挥手轨迹",values,wave,
           "除通过数外各项取中位数。胸廓坐标下肩到腕的横向宽度取举手段 P95−P5。按 30 Hz 计算，轻平滑 σ=1.25 帧。"
           "完整横摆要求有明显往返、宽度至少 19.5 cm、单程中位幅度至少 14.5 cm、时长 7 到 35 帧，横向运动占比至少 55%。"
           "高频占比取横向速度 4 Hz 及以上能量，仅作辅助，须看未平滑的原动作。"
           f"训练侧 {real['n']} 段真人素材的宽度与单程幅度中位数分别为 {real['width_cm']:.1f} 和 {real['sweep_cm']:.1f} cm。"
           "30 与 40 cm 的幅度分布和左右手分项用于描述误差，不参与选档或打分。侧向占比按各帧横移绝对值之和与三维路径长度之比计算。"+onset_note),
      grid("指向的回撤与持续性",values,point,
           "到位要求腕部向外超过 27.5 cm，肩腕距离超过 38.5 cm，腕高相对肩处于 −20.5 到 32 cm，连续至少 5 帧。"
           "两次到位之间连续 4 帧横撤 11.5 cm、下落 15 cm 或缩短 10 cm 任一项达到阈值就记重复风险。"
           "末尾自然收手不算重复。单次稳持另要求腕部在局部中位点 9.5 cm 内至少 18 帧，容许间断 2 帧。"
           "额外列出把三个回撤阈值同时缩放到 80% 和 120% 后的命中数。仅检查结论敏感性，不更改正式结果。"+onset_note),
      effects(obs["paired"]),
      grid("整链与原始验收",values,primary,"多轮与压力测试均使用上一段实际导出结果的最后 20 帧。整链要求每一段都通过，压力组采用 8 份前缀 × 16 个噪声。"),
      grid("动作、方向与时长",values,brief,"分数沿用参考骨架口径。原时长与换时长是成对输入。每个噪声对应 8 条短挥后起。"),
      grid("静止、起立、接缝与站姿",values,protection,
           "双数按原时长 / 换时长排列。地面统计按实际显示网格的帧数计算。站姿报告位移中位数，仍需观察是否紧绷。"),
      grid("拍手、敬礼与斜上指",values,lambda v: {**movement(v), **v["direction"]},
           "双数按参考 / 显示骨架排列，头部两项按俯仰 / 偏航。间隔与幅度为中位数。腕部轨迹由原生旋转正向计算。"
           "斜上指要求腕相对肩向外超过 18 cm、向上超过 16 cm、肩腕距离超过 39 cm 并持续至少 9 帧。"
           "最高和最外各取每段峰值后求中位数。敬礼要求连续 7 帧腕头距离小于 23.5 cm，另考查方向、高度和移动量。"),
      grid("接触与相交",values,impact,
           "逐帧对手与对侧手、手与头的三角网格做相交检查。窗口为目标事件，另列全生成段及固定 R8 事件对照。"
           "拍手近距取各次闭合点中第二小的顶点间距，其余近脸动作取连续 7 帧最大间距的最小值，再按片段取中位数。"
           "零相交不代表一定有真实接触，顶点最近距离也不等于穿透深度。"),
      *latency(perf),components(),*development()]
    return tables,values
