# Round 1 · 地坐续写的离线准备

关联 [motion-gen #10](https://github.com/weiguang52/motion-gen/issues/10) 和 [视频管线 PR #2](https://github.com/weiguang52/tw_video_pipline/pull/2)。本文记录 Round 1 完成时的转换、数据契约、冻结题目和离线适配器自检。下表不含后续的 2,000 步实验，后续进展见 [#10](https://github.com/weiguang52/motion-gen/issues/10)。未接入线上服务。

<a id="ddpm-time"></a>

## 272 v2 的 DDPM 时间契约

**2026-12-12 更正。** 旧提交 `03ff839` 把离散索引直接传入 272 主干。`DDPMContinuousTimestepEmbedder` 会先截到 [0, 1] 再乘以 999，使全部正索引使用同一时间嵌入。旧的 272 自检只能证明开关和梯度路径能够运行，不能证明时间输入正确。旧增量不得用于续训或效果比较，须从未修改的 S_B 190k EMA 初始化。Lite 的流时间不受此问题影响。

- 训练时给 `q_sample` 传原始整数索引。调用 `Backend.predict` 时仍给原始整数，入口按原始调度长度转换为 `float32(t)/(T-1)`，与上游 `SpacedDiffusion` 的包装器一致。
- 使用 50 步 logSNR 子序列时，先用映射表查回原调度的索引。不得直接将 0–49 当成完整 1,000 步调度，不重复归一化。HY 已使用 [0, 1] 的连续时间，原样传入。
- 新增 CPU 测试检查全部 1,000 个时间位置、越界与浮点误传、加噪与模型输入分别取值、非均匀子序列，以及 HY 时间不变。另在离线设备固定 10 条无前缀样本的初始和逐步噪声，对比 S_B 原生 50 步采样器。修正后 22 点 FK 平均差约 0.00025 mm，最大差约 0.00158 mm。

## Round 1 历史结果

下表为更正前的自检记录。272 v2 的损失、梯度和响应量不用于选择模型。后续双路对照见 [issue #10](https://github.com/weiguang52/motion-gen/issues/10)。

| 检查 | HY-Motion-Lite | 272 v2 |
|---|---:|---:|
| 冻结起点 | Lite 原始 motion_transformer | S_B 190k 的 model_avg |
| 编解码最大 FK 往返，44 段 7,760 帧 | 0.000269 mm 以内 | 0.000300 mm 以内 |
| 训练目标 | 连续时间速度 | DDPM 预测干净样本 |
| 适配器可训练参数 | 6,875,136 | 926,464 |
| 完成更新，微批 8，无累积 | 200 | 200 |
| 有非零梯度的参数张量，第 1 → 第 2 步 | 38 → 76 / 76 | 18 → 36 / 36 |
| 裁剪前梯度范数区间 | 0.02568–2.26963 | 0.01861–1.79296 |
| 有效监督标量数 | 34,012,371 | 45,628,622 |
| 训练段耗时，排除加载和文本预编码 | 25.01 秒 | 16.13 秒 |
| 训练段峰值分配，排除独立文本预编码峰值 | 4.08 GiB | 1.06 GiB |
| 关闭适配器，最大绝对误差 | 0 | 0 |
| 屏蔽下身后替换下身数值与姿态标签，最大差异 | 0 | 0 |
| 固定其余输入后换支撑参考，未来帧最大差异 | 0.1875 | 0.03125 |

两路分别启动，在一张隔离的 4090 上顺序运行。对照为相同输入和精度下未挂钩的主干。全部增量张量都有更新，重载后逐元素相同。支撑差异仅表示条件有响应，两个主干的输出量纲不同，不能按响应大小或训练损失排名。未用 HY 输出训练另一条路线。

### 数据与物理表示

原始输入为视频管线的单侧实拍和已批准回源的 43 段。SMPL 零体型 22 关节、右手 Y 向上、米、30 Hz。统一身体旋转为根世界矩阵和 21 个父局部矩阵，使用骨盆减静止骨盆得到 SMPL 平移，头相对上胸为 R12 × R15。仅保留身体关节，不推断手指。计算 FK 后检查位置和冗余通道，禁止从 22 点反解代替原始旋转。

- **201D**　前三维为平移，接着 22 个关节各自取前两列按行交错展平，最后 66 维为 22 个 FK 点减去本帧骨盆，保留世界朝向。解码以旋转为准，独立位置残差保存在 `position_residual`。换为显示用骨架时要重新补偿其静止骨盆。
- **272D**　平面增量 2、朝向增量 6、局部点 66、局部点逐帧差分 66、22 个前两行式旋转 132。根保留去偏航后的倾斜。保存起始朝向及含最低高度的原点才可逆。未提供上下文时沿用原实现的零原点、单位初始朝向。原参考编码逐元素一致，参考解码与本实现的 FK 最大点差小于 0.000362 mm。
- **独立位置假设检验**　上游提交 4e426f5，8 句 × 3 种子、每段 180 帧，16 步，CFG 5。取未经平滑的 `latent_denorm`，同配置复跑逐元素一致。在零体型 SMPL 上，骨盆相对位置的均值误差 9.725 mm、中位 6.169、P95 31.888、最大 202.285。去偏航、逆根、减平移、绝对位置对应的均值为 133.627、176.146、229.799、1,632.669 mm。相同骨盆相对口径，SMPL-H 中性体型 9.725、木偶显示骨架 29.569、SMPL-X 中性体型 38.254 mm。结论限于这批样本，不能凭 FK 指标推断上游训练集精确人体资产，也不能将原始网络冗余分支视为无误差。
- **训练数据**　200 步只使用训练划分的 512 个不同原始组，含 334 个普通全身、176 个手势相关、2 个地坐转场。两路均抽取 1,600 个样本槽，共 201,247 个未来帧，304 次上身掩码、479 次随机时段掩码。原生回源的 43 条仅用于转换、契约验证与读取共同静止骨架，未作为本轮适配监督。7 条整段候选仍需复核，其余 36 条隔离。
- **核对值**　自检清单 SHA-256 为 `31096e4bb78b778cd75dc02b8e4c37a0e589c1b2857490b54ab337f17c6143b1`。两路完整抽样顺序、裁剪、历史、部位与时段记录的 SHA-256 均为 `d07cdec85adae0396fe2f2a3692d99cb3c2002a85e3411f0c2f6b57f35db21e3`。

## 如何复现

从仓库根目录开始。仅使用已授权、可信的本地模型与非商业研究数据。下列变量由调用者指定为绝对路径。

| 变量 | 对应内容 |
|---|---|
| D272、NATIVE、VIDEO_NATIVE | HumanML3D 272 SMPL neutral0 v2、视频管线 approved43、单侧实拍的独立原生目录 |
| HY_ROOT、HY_WEIGHTS、HY_PY | 许可的 HY-Motion-1.0 源码含本地 ckpts 和 stats、Lite 权重目录含 config.yml 及 latest.ckpt、相应 Python |
| V2_ROOT、V2_WEIGHTS、V2_PY | S_B 190k 的冻结训练源码含人体依赖、含 args.json 与 model000190000.pt 的目录、相应 Python |
| TEXT2MOTION_LM_ROOT | 冻结 272 的 DistilBERT 与 CLIP 目录的共同父目录 |
| GPU | 已确认空闲的单卡编号。避免使用在线服务占用的卡 |

从独立进程入口 `launch.py` 启动，以各主干上游根目录为工作目录，防止同名 model、serve、data_loaders 或 train 包冲突。上游源码和权重均只读。Python ≥3.10，转换和契约用 NumPy。训练需各上游环境、支持 BF16 的 CUDA、PyTorch 和本地文本资产。以下实验输出只写入新目录。

```bash
export M="$PWD" R="$PWD/outputs/round1-local"
mkdir -p "$R"
export CUDA_VISIBLE_DEVICES="$GPU" USE_HF_MODELS=0 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export TEXT2MOTION_LM_ROOT PYTHONDONTWRITEBYTECODE=1
python -m unittest discover -s tests -p 'test_round1.py'
(cd "$HY_ROOT" && "$HY_PY" "$M/round1/launch.py" probe "$HY_WEIGHTS" "$R/probe.npz")
(cd "$V2_ROOT" && "$V2_PY" "$M/round1/launch.py" audit "$NATIVE" "$VIDEO_NATIVE" \
  --reference --probe "$R/probe.npz" --output "$R/audit.json")
python -m round1.benchmark "$D272" "$R/frozen"
python -m round1.benchmark "$D272" "$R/frozen" --verify
python -m round1.prefixes "$D272" "$R/frozen" "$NATIVE" "$R/history"
python -m round1.prepare "$D272" "$R/frozen" "$NATIVE" "$R/pack" --limit 512
```

探针默认核对统一零体型和上游木偶骨架。可给 audit 另传 `--extra-rigs`，文件为每键一个 [22,3] 静止骨架的数值 NPZ，供本地 SMPL-H / SMPL-X 对照。未经许可不能分发静止骨架、动作、文本塔或任何训练资产。

### 两路自检

```bash
run_adapter() {
  local arm="$1" mode="$2" root py weights
  shift 2
  case "$arm" in
    hy) root="$HY_ROOT"; py="$HY_PY"; weights="$HY_WEIGHTS" ;;
    v2) root="$V2_ROOT"; py="$V2_PY"; weights="$V2_WEIGHTS" ;;
    *) return 2 ;;
  esac
  (cd "$root" && "$py" "$M/round1/launch.py" train \
    --arm "$arm" --pack "$R/pack" --dataset "$D272" --frozen "$R/frozen" \
    --weights "$weights" --out "$R/$arm-$mode" --mode "$mode" \
    --seed 20261212 --micro 8 --frames "${FRAMES:-150}" --lr 0.0001 "$@")
}
run_adapter v2 load && run_adapter v2 check
run_adapter hy load && run_adapter hy check
python -m round1.verify_pair "$R/hy-check" "$R/v2-check" "$R/pack"
```

`load` 不做优化器更新。每个 `check` 固定 200 次真实更新，权重、文本塔和归一化保持冻结。输出 config.json、steps.jsonl、adapter_0200.npz 与 verified.json。最后一份文件只会在所有自检、有限性、关条件和增量重载检查通过后出现。权重使用可信本地文件与 `weights_only=True`，适配器存纯数值 NPZ。

A2 首层为 `W(m⊙x_t)+b+Σ(1−m_g)e_g`，另加零末层的历史和支撑编码。全身回放也随机遮挡。局部样本仅暴露审核过的头颈、左臂或右臂局部旋转，根、腿、依赖它们的位置和速度、源支撑标签、对应噪声、损失均屏蔽。历史由可见过去帧构成，目标支撑可单独传入。每个样本按自身有效未来标量求均值。HY 采用 `x_t=(1−t)ε+t x`，目标为 `x−ε`。272 保持原来的噪声日程和 x0 预测。两路都裁剪全局梯度范数至 1，272 的注意力和 LayerNorm 使用 FP32。Lite 的 18 层注入 36 组秩 32 的低秩增量，272 的 8 层 MLP 有 16 组同秩增量。禁用时所有增量旁路。钩子只供进程内串行实验，不适用于并发服务。

## 固定评测与文件格式

- `cases.jsonl` 的 SHA-256 为 `427acb70a3b0e540b05919eb30ff6ecb80b82b3a83b7d1ee118b7aaee103068f`。原始组来自 test 5 条和 val 3 条，每条选 5 个不同末帧，每个前缀 20 帧。排除训练同源和镜像后，8 个演员目录仍与原 272 预训练有重叠，本轮适配额外排除这些目录。无法核实 Lite 预训练全部来源。未宣称演员完全未见。
- 40 个末帧的骨盆相对最低足点为 0.105–0.160 m。每个起点固定同一前缀、时长、五个种子，分别只要求新上身动作、原地保持、明确起立。表达覆盖左右挥手、左右指向、抱臂、展开双臂、点头、摇头、耸肩与拍手。3 秒和 6 秒各 300 题，时长与具体表达没有完全交叉，不据此推断独立时长效应。只向模型传递过去，禁止把后文或原始序列结尾作为条件。
- 每个配置用独立 ratings.csv，六列分别表示支撑与状态顺序、表达和侧别、按令保持或起立、边界连续、接触合理、自然度。每项填 0 或 1，保持/起立的表达项检查是否收束多余动作。前三项全通过为语义成功，六项全通过为联合成功。不得把空评分当 0。
- 使用 `python -m round1.benchmark "$D272" "$R/frozen" --paired "$BASE_CSV" "$TEST_CSV"`。按原始组等权、配对、整组有放回抽样 10,000 次。输出点估计、双侧 95% 区间和单侧 95% 下界。续写与等信息独立生成比较时，建议语义差值 ≥0 且单侧下界 ≥−0.03。仅 8 个原始组，区间不稳定，不能将 600 题当 600 个独立样本。
- [四文件字段与验收](round1-contract.md) 和 [清单 JSON Schema](../round1/manifest.schema.json)。已用 44 段逐一写入和读取。没有机器人参考的 44 份都被 `--require-robot` 正确拒绝。

## Round 2 入口与停止条件

**以下是通用入口的前置条件。** 每个新数据包需取得视频管线 #1 的实际验收记录，复核真实地坐、转场和上肢标注，重新固定两路共享的数据包。不要把只有两条地坐回放的自检集直接当正式数据。回放按来源无放回洗牌，数量不足不会把少数短片反复填满固定配额。

追加获批样本时，准备包命令传 `--approval`。JSON 中的 records 每行含 id、sha256、reviewer、reviewed、geometry_checked、no_furniture_dependency、pool、text 和 parts。三项确认必须为真且内容对应整段。floor 还需是已筛出的候选，姿态为 floor_seated、家具借力为 no，support_hands 必须已判定，parts 为空。local 只允许 head、left_arm、right_arm 的子集，须提供审核后的局部文本并确认 local_caption_reviewed。局部监督不得使用需椅背、桌面或支撑手借力的动作。需要局部裁剪的片段先重新审核和版本化。原始许可、同源排除和双方哈希在准备阶段核对。

两路核对清单后，`--acceptance` 应指向负责人对该版本的确认 JSON，含 issue（tw_video_pipline#1）、canonical30_accepted、reviewer、evidence、train_manifest_sha256 和 max_updates_per_arm。该文件是流程记录，不提供数字签名验证。确认前保持默认 load。确认后复用上文函数，指向已验收的新包和新输出目录。

```bash
FRAMES=210 run_adapter v2 pilot --acceptance "$ACCEPTANCE"
FRAMES=210 run_adapter hy pilot --acceptance "$ACCEPTANCE"
```

每路固定 2,000 次更新，微批 8、累积 4、全局 32。500、1,000、2,000 步输出增量。若梯度异常、关闭条件不能恢复、掩码泄漏或仅会保持低姿态，应先定位原因。后续单独比较生成质量、真实输入冷/热耗时、接触和连续性。自检入口不会合并分支、切换线上权重或改动机器人环境。
