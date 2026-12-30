"""Package the private four-way review without an HTTP server or asset downloads."""
from pathlib import Path
import argparse
import base64
import json
import os

from round1.codec import check,sha256
from round3.protocol import load_json
from .compare import ROLES
from .data import root


def sections(trial="http"):
    base=root()/trial
    result=load_json(base/"comparison.json")
    audit=load_json(base/"audit.json")
    check(audit["comparison"]==sha256(base/"comparison.json"),"mismatched review sources")
    vs=[result["variants"][key] for key in ROLES]
    extra=[audit["details"][key] for key in ROLES]
    def line(label,values):
        return [label,*map(str,values)]
    def score(tag,kind,prop="passed"):
        return [v["groups"][tag][kind][prop] for v in vs]
    def display(tag,name,prop="passed"):
        return [e[tag]["native"][name][prop] for e in extra]
    def interval(seed,tag):
        d=result["ci"][str(seed)][tag]
        return f'{d["pp"]:+.1f}（{d["ci"][0]:+.1f} 至 {d["ci"][1]:+.1f}）'
    blocks=[]
    def block(title,body,rows=None,tail=""):
        blocks.append(dict(title=title,body=body,rows=rows,tail=tail))
    rows=[]
    for tag,name in (("primary","原时长"),("swap","互换时长")):
        g=[v["groups"][tag] for v in vs]
        for kind,label in (("express","表达"),("hold","静止"),("rise","完整起立")):
            rows.append(line(name+" · "+label+" / 200",score(tag,kind)))
        rows.append(line(name+" · 方向准确 / 80",(v["side"] for v in g)))
        rows.append(line(name+" · 接缝 / 600",score(tag,"overall","seam")))
        rows.append(line(name+" · 显示骨架表达 / 200",score(tag,"express","native_pass")))
    rows.extend([line("新动作 · 参考 / 192",score("novel","overall")),
                 line("新动作 · 显示 / 192",display("novel","all")),
                 line("多轮全部成功 / 48", (v["groups"]["turns"]["multi"]["ok"] for v in vs))])
    block("01　同题续写与导出","四栏都经过独立隔离接口、平滑与 NPY 导出，R6 启用手掌修正。默认在同一参考骨架上复核。另列显示骨架的结果，正是视频所用的身体比例。两套骨长的差异会影响手到头部距离、举手和侧别判定。",rows,
          "固定 8 个来源组做配对重采样，5,000 次抽样的描述性 95% 区间以百分点计。R7 减 R6 的原时长表达差值依次为 A "+
          interval(20261213,"primary")+"、B "+interval(20261214,"primary")+"。样本来源有限，A 组参与过诊断，不能据此推断整个产品动作的通过率。")
    tables=[]
    for name,title in [("clap","拍手"),("wave_r","右挥"),("wave_l","左挥"),("nod","点头"),
                       ("shake","摇头"),("point_r","右指"),("point_l","左指"),("open","展臂"),
                       ("arms","抱臂"),("shrug","耸肩")]:
        tables.append(line(title+" · 原 / 互换（各 20）",
             (str(v["groups"]["primary"]["actions"][name])+" / "+str(v["groups"]["swap"]["actions"][name]) for v in vs)))
    block("02　哪些表达容易丢失","关节运动须发生在地坐区间内。单侧指令还须排除双侧同时命中。每条只要有一个必要条件失败就不计通过。",tables)
    lim=load_json(base/"limits.json")
    check(lim["source"]==sha256(base/"audit.json"),"wrong residuals")
    intervals=[lim["variants"][role]["primary"] for role in ROLES]
    g=[v["groups"]["primary"]["clap"] for v in vs]
    real=audit["train"]["clap"]["real"]
    rows=[line("重复合拢 / 20",(s["repeat"] for s in g)),
          line("双腕开合中位 · cm",(f'{s["excursion_cm"][1]:.2f}' for s in g)),
          line("合拢间隔中位 · 秒",(f'{s["intervals_s"][1]:.3f}' for s in g)),
          line("间隔 P10–P90 · 秒",(f'{s["intervals_s"][0]:.2f}–{s["intervals_s"][2]:.2f}' for s in g)),
          line("合拢次数中位",(s["closures"][1] for s in intervals)),
          line("接近 32 帧的间隔 / 全部间隔",(f'{s["near32"]} / {s["repeats"]}' for s in intervals))]
    block("03　拍手的幅度与频率",
        f'真实局部样本 {real["n"]} 条，其中 {real["repeat"]} 条有至少两次合拢。其开合幅度中位 {real["excursion_cm"][1]:.2f} cm，合拢间隔中位 {real["intervals_s"][1]:.3f} 秒。只在相邻合拢之间计算，先对每段取中位，再汇总。',rows,
        "接近 32 帧指该次间隔在 31 至 33 帧。腕间距的极小值只是合拢线索，无法证明手掌真实接触。")
    rows=[]
    for k,s in (("salute","敬礼"),("wipe","擦汗"),("drink","端杯喝水"),("diagonal","左斜上指"),
                ("palms","合掌"),("overhead","双手上举")):
        rows.append(line(s+" · 参考 / 显示（各 32）",(str(e["novel"]["normalized"]["actions"][k]["0"]["ok"])+" / "+
                          str(e["novel"]["native"]["actions"][k]["0"]["ok"]) for e in extra)))
    block("04　旧引导以外的 6 类动作","每项覆盖 8 个历史、2 个时长和 2 个噪声种子。新增的完整提示句没有出现在 348 条训练语句中，训练时仍可能见过类似动作。没有物体模型、手指或目光真值。",rows,
          "新增动作配对差值与区间（百分点）为 A "+interval(20261213,"novel")+"、B "+interval(20261214,"novel")+"。请结合敬礼、喝水的视频核对代理判定。")
    g=[v["groups"]["turns"]["multi"] for v in vs]
    rows=[line(title+" / 16",(v[str(i)]["ok"] for v in g)) for i,title in enumerate(
             ("起立 → 右挥","右挥 → 起立","点头 → 拍手 → 起立"))]
    for i in (1,2,3):
        n=g[0]["joins"][str(i)]["n"]
        rows.append(line(f"接缝 {i} / {n}",(v["joins"][str(i)]["seam"] for v in g)))
        rows.append(line(f"接缝 {i} · 关节跳距 P95 cm",(f'{v["joins"][str(i)]["join_m"][1]*100:.2f}' for v in g)))
    rows.append(line("首段起立 · 首次连续站立 秒",(f'{v["0"]["turns"][0]["time_up"][0]:.2f}' for v in g)))
    rows.append(line("站立挥手 · 水平位移中位 cm",(f'{v["0"]["turns"][1]["drift"][0]*100:.2f}' for v in g)))
    rows.append(line("地坐表达 · 位移 P95 cm",(f'{e["turns"]["normalized"]["drift"]["sitting"]["xz_end_cm"][1]:.2f}' for e in extra)))
    rows.append(line("起立时转向超过 90° / 48",(e["turns"]["normalized"]["drift"]["rising"]["over90"] for e in extra)))
    block("05　逐段回喂","每条请求生成 75 帧。下一段仅使用上一次真实响应尾部的 20 帧，经统一骨架转换后逐段核对哈希。起立计时以首次连续 12 帧判为站立的起点计算。",rows,
          "接缝只检查边界的关节角速度与位置变化。持续站立也可能有平移或转向，起立过程中必要的换支撑位移另计。R7 的站姿表达约束较强，仍需检查动作是否僵硬。")
    rows=[]
    def region(tag,key):
        return [v["groups"][tag]["surface"]["all"][key] for v in vs]
    for label,k in (("足底低于 0 cm","feet0"),("足底低于 −1 cm","feet1"),("足底低于 −5 cm","feet5"),
                    ("去掉前 6 帧后仍低于 −1 cm","deep_after_entry"),("双脚均高于 8 cm","floating"),
                    ("手部低于 −5 cm","hands5")):
        rows.append(line(label+" · 帧",region("primary",k)))
    for label,k in (("足底最深","feet_min_cm"),("手部最深","hands_min_cm")):
        rows.append(line(label+" · cm",(f'{v:.2f}' for v in region("primary",k))))
    rows.append(line("起立腕心低于 −5 cm / 200",score("primary","rise","native_wrist")))
    rows.append(line("起立峰速超过 740°/s / 200",score("primary","rise","fast")))
    for tag,name in (("swap","时长互换"),("novel","新动作"),("turns","多轮")):
        rows.append(line(name+" · 足底深穿帧",region(tag,"feet5")))
    block("06　足底与手部完整轮廓","主表每版逐帧重建 81,000 帧，每帧 24,256 个顶点，足部占 2,892 个、手部占 4,598 个。“深穿”指低于地面超过 5 cm，按帧独立累计，相同帧可能同时涉及手和脚。",rows,
          "沿用每条历史的地面基准，不对成片单独抬高。指关节使用默认模板。腕心和掌指深穿分开看。")
    rows=[]
    for tag,name in (("primary","原时长"),("swap","互换时长")):
        for label,k in (("表达","express"),("静止","hold"),("起立","rise")):
            rows.append(line(name+" · "+label+" / 200",(v["raw"][tag][k]["passed"] for v in vs)))
        rows.append(line(name+" · 单侧 / 80",(v["raw"][tag]["side"] for v in vs)))
    rows.append(line("无前缀逐元素一致 / 160",(v["raw"]["primary"]["bitwise"] for v in vs)))
    rows.append(line("无前缀语义成功 / 160",(v["raw"]["primary"]["no_history"] for v in vs)))
    for k,name in (("0_hot","文本热"),("0_cold","文本冷"),("90_hot","3 秒热"),("180_hot","6 秒热")):
        rows.append(line(name+" · P50 / P95 ms",(" / ".join(f"{x:.1f}" for x in v["timing"][k]) for v in vs)))
    block("07　原始动作和服务时延","原始评测沿用固定批次 10，与逐个真实请求的导出表分列。无前缀采用原版原路径。时延来自相同的隔离服务、RTX 4090 与 16 次前向，每版 80 对请求，3 秒和 6 秒各 40 对。",rows,
          "热请求复用文本编码，冷请求的文本未缓存。全部禁用动作结果缓存，模型启动与编译不计。仅用于离线研究，未接入线上服务。")
    if trial=="http" and (root()/"source_trial/summary.json").exists():
        work=root()/"kinetic_train"
        intervention=load_json(root()/"source_trial/summary.json")
        rows=[]
        for seed in (20261213,20261214):
            name="A" if seed==20261213 else "B"
            k=intervention["seeds"][str(seed)]
            group=[load_json(work/f"{variant}_{seed}.json")["results"] for variant in ("initial","kinetic")]
            group.extend((k["replay"],k["donors"]))
            rows.extend([line(name+" · 局部命中 / 360",(x["local_hits"] for x in group)),
                         line(name+" · 点头 / 36",(x["actions"]["nod"]["raw"] for x in group)),
                         line(name+" · 摇头 / 36",(x["actions"]["shake"]["raw"] for x in group)),
                         line(name+" · 超速 / 360",(x["over740"] for x in group)),
                         line(name+" · 合拢间隔 秒",(x["clap"]["intervals_s"][1] for x in group))])
        block("08　训练阶段的两项独立对照","这张表只看 20 条训练句配 18 组独立噪声，其他部位保持参考姿态。正式视频和上方各表均为 3,600 步版本。时序损失与来源对照均从这个检查点单独启动。",rows,
              "原版 Lite 提供的 24 条摇头参考中，3 条符合摇头检测，10 条反而符合点头。真实摇头局部片段通过 20/20。来源对照统一替换 10 个类别中的配对教师，保留开放文本回放。局部诊断不计入地坐或泛化成绩。")
        blocks[-1]["columns"]=["独立局部诊断","原 3,600 步","时序损失 +720","原配比 +300","换真实供体 +300"]
    return blocks


def package(trial,folder,name):
    check(all(k.isidentifier() for k in (trial,folder,name)),"use explicit names")
    dest=root()/folder
    f=dest/"manifest.json"
    data=load_json(f)
    check(data["plan"]==sha256(dest/"plan.json") and len(data["clips"])==53,"missing video inputs")
    template=Path(__file__).with_name("review.html").read_text(encoding="utf8")
    check(template.count("@@DATA@@")==template.count("@@MEDIA@@")==1,"structure")
    report=sections(trial)
    tracks=load_json(dest/"projections.json")
    check(tracks["manifest"]==sha256(f) and tracks["stride"]==340 and
          len(tracks["items"])==len(data["clips"]),"projection identity")
    for clip,item in zip(data["clips"],tracks["items"]):
        check(clip["key"]==item["key"],"wrong projection")
        clip["projection"]=item
    for embedded in (False,True):
        out=root()/(name+".html") if embedded else dest/"index.html"
        payload=dict(clips=data["clips"],inline=embedded,sections=report,lock=sha256(f))
        source=template.replace("@@DATA@@",json.dumps(payload,ensure_ascii=False,
                 allow_nan=False,separators=(",",":")).replace("<","\\u003c"))
        start,end=source.split("@@MEDIA@@")
        temp=out.with_suffix(".part")
        with temp.open("wb") as file:
            file.write(start.encode())
            for i,film in enumerate(payload["clips"]):
                path=dest/"videos"/(film["key"]+".mp4")
                check(film["file"]=="videos/"+path.name and film["video"]["sha256"]==sha256(path)
                      and int(film["video"]["nb_read_frames"])==film["frames"] and film["trial"]==trial,
                      "partial or wrong movie")
                track=dest/"frames"/(film["key"]+".bin")
                check(sha256(track)==film["projection"]["sha256"] and
                      track.stat().st_size==4*340*film["frames"],"damaged projections")
                file.write(f'<script id="track{i}" type="application/octet-stream">'.encode())
                file.write(base64.b64encode(track.read_bytes()))
                file.write(b"</script>\n")
                if embedded:
                    file.write(f'<script id="media{i}" type="application/octet-stream">'.encode())
                    file.write(base64.b64encode(path.read_bytes()))
                    file.write(b"</script>\n")
            file.write(end.encode())
        os.replace(temp,out)
        print(out.name,out.stat().st_size,sha256(out),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--trial",default="http")
    p.add_argument("--folder",default="review")
    p.add_argument("--name",default="Round7_Offline")
    a=p.parse_args()
    package(a.trial,a.folder,a.name)
