"""Display secondary checks without mixing additional diagnostics into original gates."""
from round1.codec import check,sha256
from round3.protocol import load_json
from .data import root
from .compare import ROLES


def analysis(trial):
    folder=root()/trial
    diag=load_json(folder/"diagnostics.json")
    check(diag["comparison"]==sha256(folder/"comparison.json"),"diagnostics changed")
    ds=[diag["variants"][k] for k in ROLES]
    def line(key, values):
        return [key,*map(str,values)]
    rows=[]
    for tag,label in (("primary","原时长"),("swap","时长互换")):
        for n,sec in (("90","3"),("180","6")):
            info=[d[tag]["duration"][n] for d in ds]
            check(all(a["n"]==100 for a in info),"duration split")
            rows.append(line(label+" · "+sec+" 秒表达 / 100",(a["passed"] for a in info)))
            rows.append(line(label+" · "+sec+" 秒表达超速 / 100",(a["fast"] for a in info)))
    for n,sec in (("90","3"),("180","6")):
        rows.append(line(sec+" 秒 · 两次采样的腕部差异 cm",
                         (f'{d["novel"]["spread_cm"][n][1]:.2f}' for d in ds)))
    def extra(name,values):
        rows.append(line(name,["—"]*4+list(values)))
    for k,label in (("normalized","参考"),("native","显示")):
        extra("敬礼 · "+label+"最近腕头距离 cm",
              (f'{d["novel"]["closest_cm"][k]:.2f}' for d in ds[-2:]))
    extra("掌指深穿 · 首帧 / 次帧 / 其余",
          (f'{z[0]} / {z[1]} / {sum(z[2:])}' for z in (d["primary"]["hand5"] for d in ds[-2:])))
    for tag,name in (("swap","互换单侧"),("novel","剔除敬礼的扩展集")):
        intervals=[d[tag]["paired"] for d in ds[-2:]]
        field="leave_one_out" if tag=="swap" else "ci"
        label=" · 变化与留一范围" if tag=="swap" else " · 变化与 95% 区间"
        extra(name+label,(f'{z["pp"]:+.1f} [{z[field][0]:+.1f}, {z[field][1]:+.1f}]' for z in intervals))
    out=[dict(title="09　时长、动作差异与接缝",rows=rows,
          body="表达超速按单条峰值超过 740°/s 计，与起立超速分开。扩展集每个时长 48 对，固定提示词和历史后更换采样种子，计算双腕相对同侧肩位置差的时间均值，再取中位数。差异大也可能是错动作，不能视为质量得分。",
          tail="敬礼沿用右腕到头距离小于 23.5 cm、腕高、侧别、至少 7 帧连续接近与移动幅度等条件。这里统计每段最近距离的中位数。空白表示此次只给 R8 补做了诊断。相对 R7 的变化以百分点计。单侧 80 条仅来自 4 组，每次去掉一组报变化范围，不作为置信区间。其余扩展集来自 8 组。")]
    if trial!="centered":
        return out
    contrast=load_json(folder/"contrast.json")
    files=[root()/tag/"comparison.json" for tag in ("http","centered")]
    check(contrast["inputs"]==[sha256(p) for p in files],"unpaired diagnostics")
    arms=[load_json(p)["variants"] for p in files]
    v=[a[k] for a in arms for k in ROLES[-2:]]
    rows=[]
    for tag,title in (("primary","原时长"),("swap","互换时长")):
        g=[r["groups"][tag] for r in v]
        rows.append(line(title+" · 表达 / 200",(r["express"]["passed"] for r in g)))
        rows.append(line(title+" · 单侧 / 80",(r["side"] for r in g)))
        rows.append(line(title+" · 重复合拢 / 20",(r["clap"]["repeat"] for r in g)))
        rows.append(line(title+" · 开合中位 cm",(f'{r["clap"]["excursion_cm"][1]:.2f}' for r in g)))
    for i,title in enumerate(("先起后挥","先挥后起","点头拍手后起立")):
        rows.append(line(title+" / 16",(r["groups"]["turns"]["multi"][str(i)]["ok"] for r in v)))
    rows.append(line("扩展 · 剔除敬礼 / 160",(r["groups"]["novel"]["without_salute"]["passed"] for r in v)))
    rows.append(line("掌指深穿帧",(r["groups"]["primary"]["surface"]["all"]["hands5"] for r in v)))
    for k,name in (("0_hot","文本热"),("0_cold","文本冷")):
        rows.append(line(name+" · P50 ms",(f'{r["timing"][k][0]:.1f}' for r in v)))
    speed=("局部速度计算也改用了静态编译，" if contrast["fused"] else "两次均未融合局部运算，")
    out.append(dict(title="10　追加采样对照",columns=["同一检查点","原采样 A","原采样 B","短动作校准 A","短动作校准 B"],
        body="两组训练权重不变。追加方案只衰减已观测局部表达初始噪声的时间均值，3 秒及以下最多衰减 65%，6 秒时为零。原始张量中每组 1,160 个对照逐元素一致，含无前缀、保持、起立和长表达。"+speed+"热、冷均计入完整导出。视频与上表展示短动作校准版。",
        rows=rows,tail="追加试验是在首轮发现短挥手问题后提出的，未另换盲测集。保留原采样的分数，不将两种采样结果拼成一个模型。"))
    from .side_pairs import material
    data,paired=material()
    q=[data["roles"][k]["stats"] for k in ROLES]
    rows=[]
    for kind,label in (("passed","参考骨架"),("displayed","显示骨架"),("joins","接缝"),("fast","超速")):
        rows.append(line(label+" / 256",(r["total"][kind] for r in q)))
    for name,key,label in (("future_frames","90","3 秒"),("future_frames","180","6 秒"),
           ("action","wave_r","右挥"),("action","wave_l","左挥"),("action","point_r","右指"),
           ("action","point_l","左指"),("original_group","True","原单侧题覆盖的 4 组"),
           ("original_group","False","另外 4 组"),("wording","0","第一种说法"),("wording","1","第二种说法")):
        rows.append(line(label+" / "+str(q[0][name][key]["n"]),(r[name][key]["passed"] for r in q)))
    from .wave_audit import material as wave_review
    quality=wave_review()
    def append_reason(family):
        by=[quality[family][k] for k in ROLES]
        rows.append(line("挥手 · 抬手后横向幅度中位 cm",(f'{r["width"][1]:.2f}' for r in by)))
        for k,label in (("reversal","未完成来回"),("width","横向幅度不足"),("brief","举手时间短")):
            rows.append(line("挥手 · "+label+" / 128",(r["misses"].get(k,0) for r in by)))
    append_reason("crossed")
    old=[paired["variants"][k] for k in ROLES[-2:]]
    extra("R8 原采样 / 256",(r["0"]["old"] for r in old))
    extra("校准后新增通过 / 退步",(f'{r["0"]["added"]} / {r["0"]["lost"]}' for r in old))
    out.append(dict(title="11　覆盖八个来源的单侧补测",
        body="冻结单侧题只覆盖 4 个来源。本次额外固定 8 个原验收来源，每个取 1 条历史，逐一执行 4 种指令、2 种英文说法、2 个时长和 2 组噪声，共 256 条。两组措辞均与局部训练和原题逐句核对过。该组在模型及采样规则冻结后单独执行。",
        rows=rows,tail="各行是同一批样本的不同切分，不能相加。补测更换了措辞和噪声，沿用部分历史来源，未另行招募新演员。补测结果不混入原来的 600 题。未完成来回指抬手时长和幅度都够，但缺少明显的波峰或波谷。"))
    stress=load_json(root()/"stability/summary.json")
    check(stress["design"]==sha256(root()/"stability/design.json"),"unstable chain set")
    all_s=stress["roles"]
    main=[all_s[k]["stats"]["normalized"] for k in ROLES]
    rows=[]
    for field,title in (("chains","整条通过 / 128"),("wave","首段挥手 / 128"),("rise","后段起立 / 128"),
                        ("joins","接缝 / 256"),("yaw90","起立转向超过 90° / 128"),
                        ("all8","全部 8 组均通过的噪声 / 16"),("none","全部 8 组均未通过的噪声 / 16")):
        rows.append(line(title,(d[field] for d in main)))
    rows.append(line("显示骨架整条通过 / 128",(all_s[k]["stats"]["native"]["chains"] for k in ROLES)))
    append_reason("stability")
    extra("R8 原采样 · 整条通过 / 128",
          (all_s["initial_"+k]["stats"]["normalized"]["chains"] for k in ROLES[-2:]))
    for v,label in (("r7","对 R7"),("initial","对原采样")):
        delta=[stress["change"][k][v] for k in ROLES[-2:]]
        extra("整条变化 · "+label+"（百分点）",
              (f'{r["pp"]:+.1f} [{r["ci"][0]:+.1f}, {r["ci"][1]:+.1f}]' for r in delta))
    out.append(dict(title="12　先挥后起对生成噪声是否敏感",
        body="原来 16 条链只用了两组噪声。这里固定同一句话和原来的 8 条历史，换 16 组新噪声。每次先请求 2.5 秒挥右手，再把实际导出末尾 20 帧送入下一次 2.5 秒起立请求。两段都通过才算一次成功。",
        rows=rows,tail="这些是追加诊断，不替换 48 条原始多轮。按噪声成对重采样 5,000 次，方括号为 95% 描述区间。历史和措辞固定，结果仅描述对噪声的敏感性。"))
    from . import gaps,crossings
    distance=gaps.material()
    mesh=crossings.material()
    rows=[]
    for act,label in (("clap","拍手 / 双手"),("salute","敬礼 / 右手与头")):
        gap=[distance[k][act]["stats"] for k in ROLES]
        hit=[mesh[k][act]["stats"] for k in ROLES]
        rows.append(line(label+" · 间距中位 cm",(f'{v["p_cm"][1]:.3f}' for v in gap)))
        rows.append(line(label+" · 间距 P90 cm",(f'{v["p_cm"][2]:.3f}' for v in gap)))
        rows.append(line(label+" · 存在交叉的片段",
                         (f'{v["clips"]} / {v["measured"]}' for v in hit)))
        rows.append(line(label+" · 交叉帧 / 抽检帧",
                         (f'{v["crossings"]} / {v["tested"]}' for v in hit)))
    contact={k:{a:v["cases"] for a,v in mesh[k].items()} for k in ROLES}
    out.append(dict(title="13　掌指是否相交",contacts=contact,
        body="腕距合拢和手到额头都不能直接证明真实接触。按显示骨架做额外检查，双手各 2,299 个顶点，头部 1,825 个顶点。拍手取每段各次合拢时最近顶点距离的第二小值。敬礼取连续 7 帧中最小的最大间距。间距只测顶点，无正负号。",
        rows=rows,tail="另查拍手各次合拢帧和敬礼最近 7 帧内，是否有三角形边穿过另一表面的三角形内部。只计严格穿过，排除共面、端点接触和跨区域三角形。固定手型，未拟合手指。未检出交叉并不证明无碰撞。本表不改变旧口径分数，建议用第 07、09、11、45、46 段的交叉帧按钮跳转。"))
    return out
