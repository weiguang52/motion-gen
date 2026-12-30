# RT6 · 验收和复现

[评审决定](https://github.com/weiguang52/motion-gen/issues/13#issuecomment-8217662425) · [选定配置](selection.json) · [四组实验与动画](../round2/README.md) · [逐例核验](verify.py)

**RT6 通过 #13 追加验收，在实验分支定版，未部署。** 本轮只复核第二轮已审阅的 RT6。范围限于实验分支，未改变推理机制、权重、线上路由或服务。没有处理旧历史输入中已存在的穿地。

## 版本识别

|版本|检索|明确要求收手时的控制|双臂调速所用关节|
|---|---|---|---|
|C|冻结 R13 A|原有逻辑|原有逻辑|
|RT|已校准|按已评审的进度逐步交回原生速度场|双肩|
|RT6|与 RT 相同|与 RT 相同|双肩、双肘、双腕|

RT6 复用 `r13_20261213`、b18、20 帧历史和 200 槽 CUDA Graph。调速按双肩每帧 21°、肘腕每帧 30° 分配两臂共用的时间进度，保留起始 18 帧与末帧。只在原来的收尾条件生效时执行。验收线仍是每个关节 1,000°/秒。未新增动作模板、适配器或训练任务。

**复现时同时核对模式和文件。** `WAVE_TEST_MODE=RT` 选择联合控制，`ISSUE13_TRANSPORT=1` 启用既有调速。RT6 使用 `check/arm6/matched` 中的实现，RT 使用 `check/arm6/control`。两者的运行时内部标识都叫 `RT`。只看模式字符串会认错版本。三个关键文件与 [第二轮 matched 记录](../round2/arm6_plan.json) 逐一比对。六关节版 `transport.py` 的 SHA-256 为 `77587c022f890a3a09842f57ee8f87673dcf90be17d570a8b6842f29ebf59c42`。

## 历史回归

冻结输入、种子、时长、文本、批次和历史顺序。每个版本各生成 3,952 段，三版合计 11,856 段。后续请求由当前版本上一次输出的末 20 帧驱动。前 2,536 条包含地坐主集 600 条，其余 1,416 条单独补齐。这 600 条在总数中只计一次。历史输入或评分清单不一致会中止核对。

|集合|输入数|冻结 C 任务通过|RT 任务通过|RT6 任务通过|RT6 对 RT 逐例损失|
|---|---:|---:|---:|---:|---:|
|R13 站姿及闭环|1,856|1,129/1,152|1,129/1,152|1,129/1,152|0|
|R14 自然开局|80|63/64|63/64|63/64|0|
|旧地坐|2,016|1,979/2,016|1,994/2,016|1,994/2,016|0|

旧地坐相对 C 新增通过 15 条，没有从通过转为失败的样本。RT6 保留了 RT 已有的改进。与本轮及上轮 RT 对照，任务、结构和完成度判定均无变化。站姿及自然开局的结构检查共 1,936/1,936，单独标注了动作完成度的样本通过 230/266，与 RT 相同。

|检查项|RT6|
|---|---:|
|接缝失败|0/3,952|
|接缝最大关节位移、根位移、角速度|12.37 cm、5.43 cm、428.68°/秒|
|旧地坐深穿地|75/2,016，与旧名单完全一致|
|新增深穿地|0/3,952|
|双肩超限、峰值|0/3,952，568.44°/秒|
|双肘超限、峰值|0/3,952，883.30°/秒|
|双腕超限、峰值|0/3,952，977.16°/秒|

- 动作语义按原协议有标签的分母计，不同任务不合并成总准确率。1,856 条 R13 含 704 条单段、128 组三段表达、256 组站坐闭环。R14 的 80 条由 4 段原始自然历史出发，包含 8 条单段、8 组三段表达和 16 组站坐闭环。两套共 408 组三段，每个版本均逐段复核历史交接。
- 408 组三段链的姿态和接缝结构均通过。272 组站立→坐下→表达→起立链中，144 组有可评分的完整动作标签，137 组同时通过三段任务（R13 为 121/128，R14 为 16/16）。其余 128 组没有完整表达标签，只作结构检查。另有 136 组多轮表达，其中 68 组能评分，66 组通过。与上轮相同。
- 地坐覆盖主集 600、时长互换 600、新表达 192、交叉输入 256、多轮 112、连续性 256。新增穿地逐条和旧档编号比较，75 条均计入结果。原始历史手部已在末帧越线，详见[上轮独立网格证据](../round2/penetration.csv)。未平移地面、裁帧或替换输入。
- 接缝检查历史末帧与首帧的最大关节位移 ≤16 cm、根位移 ≤8.5 cm、最初三次跨帧局部角速度 ≤720°/秒。深穿地以网格最低点低于 −5 cm 计。肩、肘、腕用 30 Hz 下相邻父关节局部旋转的测地角计算，含历史末帧到未来首帧。角速度为离线筛查指标，不能推导真实执行器安全性。
- 按原协议的任务、结构和完成度逐例判断是否退化。历史输出不要求浮点数组逐位相同。用 `decode201` 对每一对样本逐帧做正向运动学（FK），取全部关节位置欧氏距离的最大值，再统计 3,952 个片段最大值的分布。

|对照|中位数 mm|P95 mm|最大值 mm|位置哈希完全相同|
|---|---:|---:|---:|---:|
|上轮 RT 与本轮 RT|0.00153|0.00336|0.02848|0/3,952|
|上轮 RT 与本轮 RT6|0.00154|0.00332|0.03566|0/3,952|
|本轮 RT 与本轮 RT6|0.00153|0.00329|0.04544|0/3,952|

重跑同一个 RT 也会出现这种级别的微小偏差。不能据此解释数值差异的成因。这组通用回归用来排查旧能力损失。专门触发收尾调速的样本另见下文的 440 对实验。

[与旧档重算的分组摘要](evidence/archive_summary.csv) 的 C 和 RT 来自上轮，RT6 来自本轮。下面的逐例记录和分组量表都来自本轮三版实际回放。

<details>
<summary>可选复核 · 两次 RT 和本次 RT6 的位置差异</summary>

在原环境中将 `R2` 指向上轮含有 `regression/RT` 和 `floor_core/RT` 的目录。`AT` 和 `A6` 分别指向本轮 `$RUN/check/arm6/control` 和 `$RUN/check/arm6/matched`。三者都以环境变量传入。在仓库根目录用已有环境执行以下 Python，原始张量仅保留在实验机上。

```python
import json, os
from pathlib import Path
import numpy as np
from round1.codec import sha256, decode201
from round12.histories import rigs
rest = rigs()[1]
dist, matches = [], []
pairs = ((0,1), (0,2), (1,2))
for part, count in (("regression",2536),("floor_core",1416)):
    folders = [Path(os.environ[k])/part/"RT"/"motions" for k in ("R2","AT","A6")]
    names = sorted(p.name for p in folders[0].glob("*.npz"))
    assert len(names) == count
    for name in names:
        xyz, hashes = [], []
        for folder in folders:
            f = folder/name
            r = json.loads(f.with_suffix(".json").read_text())
            assert r["arm"] == "RT" and sha256(f) == r["sha256"]
            hashes.append(r["motion"])
            with np.load(f, allow_pickle=False) as z:
                xyz.append(decode201(z["motion"],rest)["joints"])
        dist.append([np.linalg.norm(xyz[i]-xyz[j],axis=-1).max()*1000 for i,j in pairs])
        matches.append([hashes[i]==hashes[j] for i,j in pairs])
assert np.isfinite(dist).all() and len(dist)==3952
print("mm quantiles 50/95/100, per segment maximum over time/joints")
print("columns old-RT/current-RT, old-RT/current-RT6, current-RT/current-RT6")
print(np.round(np.percentile(dist,[50,95,100],axis=0),7))
print("hash matches",np.sum(matches,axis=0))
```

</details>

[分组量表](evidence/by_group.csv) · [三段闭环](evidence/chains.csv) · [逐例记录，gzip CSV](evidence/histories.csv.gz) · [须保留的深穿记录](evidence/watch.csv)

## 无前缀对照

按 `round13.single` 原协议在研究用 GPU 0 重放固定 16 批，每批 10 条。加载 R13 A 后，零历史分支仍经原版 Lite 采样。此测试不插入默认站姿，也不调用只接受 20 帧历史的工作进程。逐元素相同和动作表达正确分开统计。

- 无前缀 **160/160** 份 201 维原始动作张量同时与原版 Lite、冻结 R13 A 逐元素一致，最大绝对差 0。任务通过 **110/160**，判定翻转 0。
- **解码前有两次左腕超速。** 左手指向的第 18、19 条（种子 83、127）分别达到 1,690.53 和 1,209.44°/秒。两版原始张量完全一致，说明这两次尖峰在原版中已存在。如果下游直接消费未解码的数据，仍会看到这些尖峰。
- **按原生 GPU 导出后无超限。** 直接用原有解码、平滑、身体模型和 `export_chunk` 取得 30 FPS 的 `local_rot_mats`，没有为这两条增加修正。上述左腕分别变为 939.44 和 809.32°/秒。160 条的双肩、双肘、双腕峰值分别为 486.23、559.70、939.44°/秒，超过 1,000°/秒的样本为 0。每条均核对左右腕专用字段与局部矩阵相符。CPU 和 GPU 独立解码后各样本各部位峰值最大差 0.015°/秒。

[无前缀摘要](evidence/no_history.json) · [原始张量哈希及速度](evidence/no_history.csv) · [实际解码后旋转检查](evidence/decoded.csv)

## 配对延迟

同一张 RTX 4090，FP32，Euler 16 步、CFG 5、30 FPS。常规流量 80 条，另有针对性指令 16 条，每次启动共 96 个输入，每个请求连续测文本缓存未命中和命中各 1 次，两次关节位置哈希须相同。每版在六种排列中各启动 6 次，在每个位置各出现两次。合计 18 次独立启动，3,456 次正式回环计时。每次启动另做 7 个探针和 6 次热身，三版历史采集进程附带的计时不计入本表。

“冷”和“热”只指文本缓存。完整结果缓存关闭。服务器回环从发出 HTTP 到读完 NPY，包含解码、网格和导出，不含模型启动、公网、客户端显示或下游重定向。先对同轮次、同输入求 RT6 减参照的差，再取中位数。正数代表 RT6 较慢。各版本各自 P50 之差在配对结果 CSV 的 `marginal_ms` 栏另列，不能替代配对差值。

单位为毫秒。每行配对数按每个版本统计。

|请求组|缓存|配对数|冻结 C P50|RT P50|RT6 P50|RT6 对 C 配对差|RT6 对 RT 配对差|RT6 P95|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|常规|冷|480|359.74|361.48|360.48|+0.71|−0.98|392.95|
|常规|热|480|287.05|288.47|287.82|+0.55|−0.46|300.52|
|针对性|冷|96|359.41|362.85|360.20|+0.80|−2.70|393.92|
|针对性|热|96|287.21|289.48|288.22|+1.11|−1.08|297.06|

全部 96 条输入在各自版本的缓存冷热及 6 次独立启动间，关节位置哈希逐条一致。RT6 对 C 的四组配对中位差为 +0.19% 至 +0.39%，对 RT 为 −0.74% 至 −0.16%。在预先选定的 2% 工程排查参考线内。Issue 未指定硬性百分比。按启动轮次和输入两层有放回重采样 4,000 次，四组 RT6 对 RT 的差值经验 95% 区间均含零，未见明显的 P50 退化，也无法据此承诺提速。

**尾部有波动。** 针对性冷请求的 P95 从 RT 的 383.55 ms 升至 RT6 的 393.92 ms，差 +10.37 ms。两版各有 8/96 次超过 380 ms。常规冷请求的 P95 从 396.39 ms 变为 392.95 ms。针对性冷请求中，工作进程记录的推理部分 P95 为 RT 259.70 ms、RT6 259.16 ms。仅凭这些计时不能把尾部差异归因到某个模块。上述 P50 结论不覆盖 P95、并发负载或跨网络性能。

[配对结果及分时长数据](evidence/latency.csv) · [分次差值](evidence/latency_by_block.csv) · [启动与图探针](evidence/launches.csv) · [逐请求时间](evidence/timing.csv)

## 回放范围

[上轮 440 对收尾样本](../round2/arm6_trials.csv) 的 RT6 与本次运行采用相同实现。该组对比的肘腕超速告警从 21/440 降至 0/440，任务判定与严格判定均保留。站立挥动并收手在三批种子上，3 秒为 101/120，6 秒为 120/120。地坐挥动并收手在 3 秒为 0/60，6 秒为 40/60。此段引用[已审阅实验](../round2/README.md)，未计入本次 3,952 条历史。这一版仍不能保证精确次数、短时地坐收尾或实机重定向效果。

## 复验命令

在仓库根目录执行。离线验收只依赖 Python 3.10 以上标准库，检查发布清单、已选代码、每条历史配对、时间顺序、无前缀哈希、试验指标和测试记录。

```bash
python3 -B diagnostics/issue13/rt6/verify.py
```

重新生成需要原有冻结环境与私有数据，包括 R13 及 R14 的环境脚本和档案、上一轮协议、模型权重与已经准备好的 CLIP 和 Qwen。先在已配置的实验机上指定 `CLIP_SNAPSHOT`，可用 `MOTION_GEN_ROOT` 指定保存历史输出的 motion-gen 根目录。需留出 GPU 0 显存，按顺序运行。以下命令不涉及线上服务。

```bash
set -euo pipefail
rt=diagnostics/issue13/rt6
: "${CLIP_SNAPSHOT:?set the existing clip-vit-large-patch14 snapshot directory}"
export CLIP_SNAPSHOT
info=$(bash "$rt/replay.sh" init)
export RUN=$(printf '%s\n' "$info" | sed -n 's/^RUN=//p')
test -d "$RUN/check/arm6/matched"
for step in history bypass timing references decode audit; do
    bash "$rt/replay.sh" "$step"
done
# Optional on the experiment server if the Python environment lacks OpenCV.
export CV2_SITE="${CV2_SITE:-$HOME/data/tw_video_deploy/venv/lib/python3.10/site-packages}"
bash "$rt/replay.sh" units
python3 -B "$rt/verify.py" --evidence "$RUN/evidence"
```

本分支通过 352 项单测，其中仓库 332 项、上一轮 11 项、补验 9 项，无跳过。另查 6 个关节和 2 种时长的起止帧、前 18 帧、其他关节、调速开关和数值有限性。OpenCV 只在测试进程中借用服务器已有的包。

[单测摘要](evidence/units.json) · [逐项测试记录](evidence/tests.csv) · [文件校验清单](SHA256SUMS)。此次提交不包含模型、原始 NPY、视频、源历史或机器访问凭据。
