# motion-gen

## [实验 #12 · 站立续写与下肢动作](docs/issue12/README.md)

已合入的实验 #12（`79d7836e`）从 `c77c2a39` 派生。站立时，要求改变支撑、离地或移动的英文指令进入自由运动路径，纯上身原地表达继续保留站姿平衡约束。只修改研究推理和离线验证，训练步数为零。下方 R13 / R14 章节是冻结版的历史说明。

查看[量化结果与视频目录](docs/issue12/README.md)。在本地保留 `docs/issue12/` 目录结构后，可直接打开其中的 `index.html` 对照正面、侧面和左右脚高度。线上服务未切换。

本仓库用于 HumanML3D 文本到动作推理，当前支持：

- `dit`：单段文本到动作
- `ar_dit`：自回归分段生成，适合动态文本切换
- `ddpm` 采样
- `bert_clip` 文本条件

## R13 A 权重与服务

[原始适配器、配置、校验与启动说明](deploy/r13/README.md) · [下载 c720.npz](deploy/r13/c720.npz)。推理使用已有冻结研究环境。

交付入口仍按 [config.json](deploy/r13/config.json) 锁定 `c77c2a39`。合并 #12 不会自动切换在线服务。复验 #12 请使用对应实验分支，运行冻结校验请使用 `c77c2a39` 独立检出。

## 离线研究入口（冻结版历史记录）

**[冻结的 T2M 研究基线](docs/issue10_baseline.md)** 采用 R13，随附 R14 人工验收证据。首选 A（训练种子 `20261213`），保留 B（`20261214`）与 R6 对照。线上 MDM 仍使用原配置。下一阶段启动前暂停训练与推理算法调整。

在研究机的独立检出目录运行 `python3 -IB baselines/r13/verify.py`，只读核对代码、权重、运行依赖和既有证据。仅有 Git 仓库时用 `--scope code`。完整锁定值见 [lock.json](baselines/r13/lock.json)。下方历轮复算命令供查阅历史流程，冻结检查请使用上述入口。

[Round 14 自然站姿开局](docs/round14.md) 固定 4 组双臂下垂、双脚贴地的 20 帧前缀，用原有 R13 两套权重各跑 32 条序列。两组各有 16/16 条闭环通过动作判据，加入落座及表达末段髋部近地要求后各为 14/16。请复看短时挥手、点头与髋部支撑。训练 0 步，未更改推理与线上服务。

在研究服务器打开 `outputs/round14_natural_20261214/Round14_Natural_Demo.html`，可离线同步播放正侧视、按阶段定位、逐帧对照。逐段数据见同目录的 `round14_cases.csv`。加载独立研究环境后用 `bash round14/replay.sh verify` 复核已有结果。

[Round 13 站姿回正与转场支撑](docs/round13.md) 保留 R11 的 200 槽 CUDA Graph，分开判断当前支撑与转场方向，依据重力和双足位置逐步回正，并限制转场时的穿地与持续离地。两组各 256 条站立、坐地、表达、起立闭环均通过结构及硬指标。有动作判据的 128 条分别通过 121、120 条。若另外要求落座与表达末段髋部都接近地面，两组均为 91/128。摇头、指向和支撑自然度仍需看片。训练 0 步，未接入线上服务。

在研究服务器的 `outputs/round13_replay_support_20261214/fast/` 中，打开 `Round13_Quick.html` 速览 9 组，`Round13_Report.html` 查看量化表，`Round13_Review.html` 逐帧比较 R11 与 R13。建议先看 `U14_00_1` 的站姿、`M14_3` 的多轮续写、`C03_0_1_1` 的地坐指向和 `C14_0_1_3` 的起立。逐段记录见上级目录 `cases.csv`。按文档加载私有环境后执行 `bash round13/replay.sh check` 校验来源和单测，或在研究卡空闲时执行 `bash round13/replay.sh verify` 复算评分、网格、消融并解码全部视频。快速版用 `"$V2P" -B -m round13.fast_view --verify` 复查分块前后数据。

[Round 12 站姿续写与站坐动起闭环](docs/round12.md) 在 16 条真实站姿末尾分别接续 3 秒和 6 秒动作。R11 的两份权重在 64 条常见站姿三轮链上分别完成 62、58 条。完整下降仅各 74/256，叠加接触、肩速等检查后，常见动作闭环均为 0/128。保留 R6 对照和 R11 的 b18、200 槽 CUDA Graph。本轮训练 0 步，未更改线上服务。

研究服务器的 `outputs/round12_issue10_20261214/` 下，打开 `Round12_Review.html` 可以逐帧检查四路同题视频，`Round12_Routing.html` 固定同一句话对照两种意图路由，`Round12_Report.html` 查看完整量化表、按来源分卷与逐段记录。页面离线可用。加载该目录的私有环境后执行 `bash round12/replay.sh check` 校验清单，或在隔离研究卡空闲时执行 `bash round12/replay.sh verify` 重算评分、复查网格并解码全部视频。

[Round 11 地坐续写、肩部起势与匿名盲测](docs/round11.md) 使用原 R10 双种子权重，检查 20 帧历史如何过渡到新动作。表达阶段改用局部旋转路径连接双臂，缩短计算中的空白区，保留文本的位置和 16 步采样。分别报告起势峰值、完整横摆、单次指向、起立和两轮计时。研究候选未部署。

研究服务器的 `outputs/round11_issue10_20261214/` 下，`Round11_Report.html` 汇总量化表，`Round11_Review.html` 可点选肩速曲线复查 95、91 和风险片段。独立盲评请直接打开 `Round11_Blind_Quick.html` 或 `Round11_Blind.html`，保存评分用页面上的 JSON 导出按钮。加载私有环境后，运行 `bash round11/replay.sh check` 检查锁和文件，`bash round11/replay.sh verify` 重新核分与解码。

[Round 10 地坐挥手、单次指向和抬手突变](docs/round10.md) 从两组 R8 权重独立出发，用真实上肢素材、完整窗口和速度场流匹配替换折返代理。普通指向的稳定性有改善，短时左挥、斜上指、部分敬礼和常规多轮仍需复核。R10 暂不晋升，线上服务未修改。

在研究服务器的 `outputs/round10_issue10_20261213/` 先打开 `Round10_Quick.html`，再用 `Round10_Review.html` 逐帧对照，`Round10_Report.html` 查看分项表，`Round10_Onset.html` 定位初段肩部速度突变。用 `bash round10/replay.sh check` 和 `bash round10/replay.sh verify` 复核已有实验。

[Round 9 短动作、地坐续写与手部接触](docs/round9.md) 记录两组各 1,280 步的受控训练和同题复测。额外单侧动作均通过 236/256，2.5 秒先挥后起通过 115、107/128，拍手和敬礼全段未检出目标网格相交。换时长的指向降至 31、28/40。经负责人看片，R9 未晋升。保留 R6 对照，未切换线上服务。

在研究服务器的 `outputs/round9_issue10_20261213/` 打开 `Round9_Report.html` 查看 12 张实测表和噪声对照，或直接打开 `Round9_Review.html` 逐帧查看 87 段同步对照。建议先看 09、10、12 的短挥手，23、24、27、28 的指向，29、35 的掌间距离，50–52 的敬礼与 87 的擦汗。复核入口为 `bash round9/replay.sh check` 和 `bash round9/replay.sh verify`。

[Round 8 地坐表达、起立航向及手部网格复核](docs/round8.md) 记录两个种子各 2,420 步的入选增量、原采样和短动作校准的同题对照。校准版地坐表达通过 198、197/200，摇头均为 20/20，多轮起立转向超过 90° 降至 0/48。换措辞和噪声后，单侧表达仍落后 R6。拍手和敬礼还有手部网格交叉。保留原研究基线，未切换线上服务。

服务器目录 `outputs/round8_issue10_20261213/` 下，`Round8_Offline.html` 是自带 60 段视频的校准版，`Original_Offline.html` 是同权重原采样。也可分别打开 `review/index.html` 和 `original_review/index.html`。建议先比较 15–18 的先挥后起和 19–22 的先起后挥，再用 07、09、11、45、46 的交叉帧按钮查看手部。手部细节见 `Hands_Offline.html`，可在相同帧下比较 R7 和 R8 的双手、手与头、掌指与地面。复核已有实验用 `bash round8/replay.sh verify`，训练入口、服务器依赖和数据边界见文档。

[Round 7 去固定周期引导、地坐表达与多轮续写](docs/round7.md) 记录两组 3,600 步训练、同题对照和 53 段离线评审视频。原时长拍手开合中位降至约 11 cm，足底深穿降至零，新增表达通过 155/192 和 156/192。原时长与互换时长表达仍有回退，拍手节奏、摇头和起立转向待改进。仅供研究，未更改线上服务。

服务器的 `outputs/round7_issue10_20261213/` 下可直接打开 `review/index.html` 或自带视频的 `Round7_Offline.html`。建议先看 01 拍手、13 喝水、21 和 25 顺序互换、39 足底、44 摇头。

[Round 6 地面起立、手部接触与地坐续写](docs/round6.md) 记录上一轮两组 4k 精修、运行命令和 51 段视频索引。两组的起立腕心深穿和人体原始角速度超标均降至 0/200，地坐表达保持 181/200。手掌修正和动作相位是两项独立对照。机器人逆解后仍有 430/600 条超过关节速度限制，仅供离线研究，未更改线上服务。

Round 6 评审入口为 `outputs/round6_issue10_20261213/review/index.html`。先核对起立时手撑卸载、足底和挥手顺序，再看数字汇总。

[Round 5 Lite 单流续写与隔离测速](docs/round5.md) 记录父模型的训练方法。运行 `round5/entry.py train --mode load` 前，先按文档配置环境并建立受限数据清单。训练时用冻结 Lite 提供头手速度监督，续写时每个 Euler 步只跑一次 CFG 合批前向。2k 和 4k 各保存一次。4k 在原始运动上通过 181/200 条地坐表达，关掉周期引导后为 108/200。否定句和动作顺序仍不可靠。

评审页在服务器 `outputs/round5_issue10_20261213/review/index.html`。`round5.loopback --history-origin` 只用于离线测试，按已知历史对齐高度。导出通过接缝检查仍可能发生网格穿地，请同时查看「导出的 NPY 能否直接续写」与 `extra/index.html` 补测。未修改线上接口。

[Round 4 Lite 单线续写和评审说明](docs/round4.md) 记录上一轮离线配方、真实与派生数据范围、复现命令和扩训结论。使用 `round4/entry.py` 进行无更新检查、训练和冻结评测，`round4.review` 与 `round4.videos` 用于生成私有对照页与视频。无前缀调用原版，地坐时把下肢支撑和头手表达分开控制。两次 10k 复测都通过了预定条件，地坐表达较同轮 2k 仅多通过 0 条和 1 条，起立足高有所改善。右挥手与展开双臂仍各为 0/20。本轮没有更新在线模型。

[10k 同题结果与限制](docs/round4.md#10k-双种子复测)包含原版、上轮 2k、本轮 2k 和两次 10k 的逐项对照。服务器内的评审入口为 `outputs/round4_issue10_20261212/review/index.html`，私有数据及视频不随源码发布。

[Round 1 复现、评测和训练门禁](docs/round1.md) 包含 canonical30 与 HY 201D、272 v2 的转换，四文件参考契约、600 题固定配对，以及两个主干冻结的 200 步自检。所有实验从独立进程运行，不改变下方推理服务。

[Round 3 地坐续写双路复赛](docs/round3.md) 记录了视频管线 #1 的增补包、配对训练与验收结果。`round3/entry.py` 提供离线检查、训练、采样和统计入口，依赖受限的本地数据与权重。线上服务不会自动加载研究适配器。

**272 v2 时间输入更正**　加噪使用原始离散索引，调用 S_B 主干时传入归一化时间。旧版 `03ff839` 的 272 适配器不应复用。详见[时间契约与复核](docs/round1.md#ddpm-time)。

## 快速上手

### 1. 准备环境

```bash
conda create -n motion python=3.10 -y
conda activate motion
pip install -r requirements.txt
pip install -U "huggingface_hub[cli]"
```

### 2. 下载文本编码器权重

```bash
mkdir -p language_models
hf download distilbert/distilbert-base-uncased  --local-dir ./language_models/distilbert-base-uncased
hf download openai/clip-vit-base-patch32 --local-dir ./language_models/clip-vit-base-patch32
```

### 3. 下载 checkpoint

仓库默认不提交权重文件，`save/` 目录也在 `.gitignore` 中。

模型通过 ModelScope 下载：

```bash
pip install modelscope

modelscope download --model wangyicheng2/motion_gen_models
```

下载完成后，请将模型文件整理到仓库根目录下的 `save/` 目录，并确保以下路径存在：

- `save/ddpm263bert_clip_refiner_dit/model000600000.pt`
- `save/ar_ardit_cfg40_cosine600k_ctx_strongreg_genprefix_mid_steps6/model000550000.pt`

下文示例默认使用上述 `save/` 路径。

### 4. 单句推理示例

`dit` 用于单句文本生成：

```bash
python infer.py \
  --model_path save/ddpm263bert_clip_refiner_dit/model000600000.pt \
  --text_prompt "a person waves both hands" \
  --motion_length 6 \
  --out outputs/sample.npy \
  --mp4_dir outputs/sample_mp4
```

输出文件：

- `outputs/sample.npy`
- `outputs/sample_mp4/sample00_rep00.mp4`

### 4.1 DiT 固定前缀续写

普通 `dit` 支持用上一段结果的最后若干帧续写。第一次生成 60 帧：

```bash
python infer.py \
  --model_path save/ddpm263bert_clip_refiner_dit/model000600000.pt \
  --text_prompt "a person walks forward" \
  --num_frames 60 \
  --out outputs/segment_01.npy
```

第二次生成 80 个新帧，并把第一段最后 20 帧作为固定前缀：

```bash
python infer.py \
  --model_path save/ddpm263bert_clip_refiner_dit/model000600000.pt \
  --text_prompt "a person raises both hands" \
  --num_frames 80 \
  --continuation_npy outputs/segment_01.npy \
  --continuation_prefix_frames 20 \
  --continuation_blend_frames 12 \
  --out outputs/segment_02.npy
```

内部实际采样长度为 `20 + 80 = 100` 帧。扩散过程中前 20 帧始终由已知动作约束，结束后丢弃，只在结果中返回新生成的 80 帧。新段开头默认用 12 帧平滑状态和速度边界，并继承上一段根位置与朝向。`continuation_npy` 必须包含 `hml_vec`；新版 `infer.py` 还会保存 `decode_state` 供后续连续解码。旧版结果没有 `decode_state` 时会从 `hml_vec` 自动重建。

### 5. 动态文本推理示例

`ar_dit` 用于分段自回归生成：

```bash
python infer.py \
  --model_path save/ar_ardit_cfg40_cosine600k_ctx_strongreg_genprefix_mid_steps6/model000550000.pt \
  --dynamic_text_path assets/example_dynamic_text_prompts.txt \
  --out outputs/dynamic_blend.npy \
  --mp4_dir outputs/dynamic_blend_mp4
```

## 模型与入口

- `dit` checkpoint：单句文本生成整段动作
- `ar_dit` checkpoint：分段自回归生成，支持 `texts` / `dynamic_text_path`
- `infer.py`：离线推理，输出 `.npy` 和可选 `.mp4`
- `serve/generate_server.py`：HTTP 服务
- `serve/test_stream_client.py`：流式客户端示例

## 当前仓库支持范围

- `dit`
- `ar_dit`
- DDPM 采样
- `bert_clip` 文本条件
- HumanML3D 解码与 MP4 可视化

## 示例资源

- [单句推理](#单句推理)中给出了完整的英文提示词和命令。
- 多段动态文本可按下文示例逐行保存到 `assets/example_dynamic_text_prompts.txt`。
- DiT 示例动图：[assets/dit_example.gif](assets/dit_example.gif)
- DiT 跳跃开合示例：[assets/dit_jumping_jacks.gif](assets/dit_jumping_jacks.gif)
- DiT 多阶段示例：[assets/dit_multistage_example.gif](assets/dit_multistage_example.gif)
- AR-DiT 示例动图：[assets/ar_dit_example.gif](assets/ar_dit_example.gif)

### DiT

![DiT example](assets/dit_example.gif)

![DiT jumping jacks](assets/dit_jumping_jacks.gif)

### AR-DiT

![AR-DiT example](assets/ar_dit_example.gif)

![DiT multistage example](assets/dit_multistage_example.gif)

## 单句推理

```bash
python infer.py \
  --model_path save/ddpm263bert_clip_refiner_dit/model000600000.pt \
  --text_prompt "a person waves both hands" \
  --motion_length 6 \
  --out outputs/sample.npy \
  --mp4_dir outputs/sample_mp4
```

默认行为：

- 自动开启自回归（当 checkpoint 里有 `context_len/pred_len` 时）
- `guidance_param`: `dit=2.5`, `ar_dit=4`
- `num_samples=1`
- `num_repetitions=1`
- `dynamic_text_blend=0.35`
- `autoregressive_motion_blend_frames=12`

输出的 `.npy` 为一个字典：

- `motion`：`[N, J, 3, T]` 的 XYZ 关节序列
- `hml_vec`：`[N, T, 263]` 的 HumanML 表示，可作为下一次 DiT 续写输入
- `text`：文本列表
- `lengths`：每个样本的帧数
- `fps`：固定为 `20`

## 动态文本分段

`--dynamic_text_path` 用于在一段动作中按时间切换多段文本条件。

- 文本文件每行一句
- 每一行对应一个自回归窗口
- 总时长自动按 `行数 * pred_len / 20` 计算
- 对于带 `context_len/pred_len` 的 `ar_dit` checkpoint，会自动启用自回归模式，通常不需要再显式传入 `--autoregressive`

使用多段示例前，将以下内容以 UTF-8 保存到 `assets/example_dynamic_text_prompts.txt`。

```txt
a person stands in place
a person looks down and prepares to pick something up
a person bends forward slowly
a person bends lower and reaches the ground
a person picks something up from the ground
a person starts standing up
a person rises with the object
a person stands and holds the object
```

示例命令：

```bash
python infer.py \
  --model_path save/ar_ardit_cfg40_cosine600k_ctx_strongreg_genprefix_mid_steps6/model000550000.pt \
  --dynamic_text_path assets/example_dynamic_text_prompts.txt \
  --out outputs/dynamic_blend.npy \
  --mp4_dir outputs/dynamic_blend_mp4
```

## 关键参数

- `--guidance_param`：文本约束强度。数值越大，文本约束通常越强。
- `--dynamic_text_blend`：窗口切换时前后文本条件的软过渡系数，范围 `0~1`。
- `--autoregressive_motion_blend_frames`：窗口切换时前一段末尾与后一段开头的动作过渡帧数。
- `--motion_length`：单句推理时的时长，单位秒。
- `--num_frames`：精确指定返回的新动作帧数，设置后覆盖 `--motion_length`。
- `--continuation_npy`：上一段 `infer.py` 输出，用于普通 DiT 固定前缀续写。
- `--continuation_prefix_frames`：从上一段末尾取多少帧作为前缀，默认 `20`。
- `--continuation_blend_frames`：新动作开头用于平滑状态和速度边界的帧数，默认 `12`；设为 `0` 可关闭。
- `--mp4_dir`：指定后额外导出 MP4。

## 启动服务

服务启动后提供：

- `POST /generate`：一次性返回整段结果
- `POST /generate_stream`：按 AR 分段流式返回

```bash
bash serve/run_server.sh save/ar_ardit_cfg40_cosine600k_ctx_strongreg_genprefix_mid_steps6/model000550000.pt --port 8000 --device 0
```

一次性返回整段 `.npy`：

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text":"a person waves both hands"}' \
  --output results.npy
```

使用普通 DiT 服务时，`POST /generate` 会按 `session_id` 自动保存上一段动作。下面先生成 60 帧，再用其最后 20 帧约束第二次生成的 80 个新帧：

```bash
bash serve/run_server.sh save/ddpm263bert_clip_refiner_dit/model000600000.pt --port 8000 --device 0

curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text":"a person walks forward","num_frames":60,"session_id":"demo","reset_session":true}' \
  --output segment_01.npy

curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"text":"a person raises both hands","num_frames":80,"session_id":"demo","prefix_frames":20,"blend_frames":12}' \
  --output segment_02.npy
```

同一 `session_id` 的第二次及后续请求默认 `continue_from_previous=true`。不同客户端应使用不同的 `session_id`；需要从头生成时传 `reset_session=true` 或 `continue_from_previous=false`。服务端默认前缀长度和平滑长度可分别通过环境变量 `MDM_CONTINUATION_PREFIX_FRAMES`、`MDM_CONTINUATION_BLEND_FRAMES` 修改。普通 DiT 的“前缀帧 + 新帧”总长度不能超过 196。

服务端也支持多句分段输入，字段名是 `texts`：

```bash
curl -X POST http://127.0.0.1:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "a person stands still",
      "a person raises both arms",
      "a person waves both hands",
      "a person claps hands"
    ]
  }' \
  --output results.npy
```

## 流式服务

`POST /generate_stream` 会在每个自回归窗口完成后，立即返回一行 `NDJSON`。

- 单句模式：按 `motion_length` 生成，多段返回
- 多句模式：传 `texts`，一条句子对应一段
- 每段时长由 checkpoint 的 `pred_len` 和固定 `fps=20` 决定；例如 `pred_len=40` 时一段是 `2` 秒

流式多句示例：

```bash
curl -N -X POST http://127.0.0.1:8000/generate_stream \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "a person stands still",
      "a person raises both arms",
      "a person waves both hands"
    ]
  }'
```

每一行返回的 JSON 包含：

- `segment_index`
- `num_segments`
- `segment_frames`
- `segment_seconds`
- `frames`
- `seconds`
- `fps`
- `text`
- `motion`
- `hml_vec`
- `robot`
- `done`

说明：

- `motion` 是当前这一段的连续 XYZ 结果
- `hml_vec` 是当前这一段可连续拼接的 HumanML 向量表示
- `robot.root_pos` 和 `robot.root_rot_ang` 更适合直接拿去做控制参考
- 这条流式链路是stateful decode，不是“每段独立 decode 再硬拼”

## 流式客户端

自带一个最小客户端脚本 [serve/test_stream_client.py](serve/test_stream_client.py)：

- 边收流式结果，边保存每段 `segment_XXX.npy`
- 基于 `hml_vec` 做 stateful decode，保证段间连续
- 最后自动拼一个完整 `results.npy`
- 额外导出 `robot` 字段，便于机器人控制使用

多句测试：

```bash
python3 serve/test_stream_client.py \
  --url http://127.0.0.1:8000/generate_stream \
  --texts_path assets/example_dynamic_text_prompts.txt \
  --out_dir outputs/stream_client
```

单句测试：

```bash
python3 serve/test_stream_client.py \
  --url http://127.0.0.1:8000/generate_stream \
  --text "a person waves both hands" \
  --motion_length 8 \
  --out_dir outputs/stream_single
```

输出目录里会有：

- `segment_000.npy`, `segment_001.npy`, ...
- `results.npy`

`results.npy` 除了 `motion/text/lengths/fps` 之外，还包含：

- `hml_vec`：完整拼接后的 HumanML 向量序列
- `robot.joints_xyz`：完整 XYZ 关节序列
- `robot.root_pos`：根节点位置轨迹
- `robot.root_rot_ang`：根节点朝向轨迹

## 性能测试

仓库自带一个最小基准脚本 [serve/benchmark_server.py](serve/benchmark_server.py)，可以连续请求服务端并统计平均值、P50、P95。

默认同时测试：

- `POST /generate` 的整段返回耗时
- `POST /generate_stream` 的首段返回耗时和整段完成耗时

示例：

```bash
python3 serve/benchmark_server.py \
  --base_url http://127.0.0.1:8000 \
  --runs 20
```

只测流式接口：

```bash
python3 serve/benchmark_server.py \
  --base_url http://127.0.0.1:8000 \
  --mode stream \
  --runs 20 \
  --texts_path assets/example_dynamic_text_prompts.txt
```

Optional DART backend, streaming protocol, setup and validation: [DART_BACKEND.md](docs/DART_BACKEND.md).

Issue #3 adds optional unilateral-hand checking/retries; configuration, latency tradeoffs and JSON/NPY metadata are documented in docs/DART_BACKEND.md.

Optional HY-Motion Lite whole-sequence backend and 50/16/8-step audit: [documentation](docs/HYMOTION_LITE_BACKEND.md).

HY-Lite服务端动作缓存与TACD接入状态：[说明](docs/TACD_AND_RESPONSE_CACHE.md)。缓存默认关闭，命中与实际推理分开统计。

当前正式选定的 **HY-Motion-Lite 16步＋LRU生产基线**：启动、默认参数和回退见[生产说明](docs/HYMOTION_PRODUCTION.md)。TACD不替换该基线。

HY16严格一致FP32工程提速、可选编译和字典预热：[性能说明](docs/HYMOTION_PERFORMANCE.md)。生产脚本固定FP32，BF16不启用。

HY16第二轮深度提速探针（分档RoPE、局部精度、GPU后处理、AB2与CFG末段消融）：[实验说明](docs/HYMOTION_DEEP_PROBES.md)。负责人已批准GPU后处理默认开启、生产脚本默认推荐编译；其余探针保持关闭。新的生产命令与回退见该说明。
