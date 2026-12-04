# HY-Motion 第二轮提速探针（issue #7）

本轮基于c8f8b2d。负责人已在issue #7确认采用严格FP32 Euler16＋GPU后处理，生产脚本默认推荐CUDA Graph编译。GPU后处理默认开启，可显式关闭回退；其余未批准探针默认关闭。现有8018实例本次不重启，不变更权重或提示词。

## 探针与含义

- `HYMOTION_TRIM=off|naive|preserve`：64/128/256/360静态档，只裁网络计算，始终生成原360帧同种子噪声，保持ODE有效帧初值。`naive`仅用于证明联合RoPE位置移动问题。`preserve`将文本RoPE编号留在原361位置（含start token），不将文本挪到裁剪后的动作尾部。无效尾部速度补零，不参与有效输出和attention keys。
- `HYMOTION_PRECISION=strict|tf32|linear_fp16`：TF32只在网络前向内启用matmul；局部FP16只转换double/single blocks的普通Linear和SDPA，Linear输出回FP32。保留LayerNorm/QK norm、AdaLN调制Linear、RoPE、ODE状态、解码及原权重FP32；禁用半精度GEMM reduced precision reduction。不是全网half/autocast。
- `HYMOTION_GPU_POST=1`：以GPU batched float64特征分解重现Markley四元数平均；9帧高斯sigma1、端点复制，保留原运算含义。原函数虽然名为smooth_with_slerp，实际执行Markley平均。SG11/poly5包括mode=interp边界多项式，不替换成简单same-padding卷积。22关节FK同步提供GPU版本，保留原独立CPU路径作参考。
- `HYMOTION_SOLVER=ab2`：适用于当前rectified-flow速度场的等步长Adams-Bashforth二阶法，第一步Euler启动，后续1.5v当前−0.5v上一；每步一次前向。未套用不匹配的DPM-Solver++扩散噪声公式。
- `HYMOTION_CFG_TAIL=3|4`：末段仅计算条件batch1，再复制其输出供原CFG公式还原条件预测；不是先算完无条件分支再丢掉。元数据记录真实网络调用数和batch分支数。
- `HYMOTION_TORCH_COMPILE=1`：沿用此前reduce-overhead编译；裁剪时预热各静态长度档。编译启动时间另报，不计入热请求速度。
- `HYMOTION_PROFILE=1`：同步测采样与后处理阶段，所有同组消融配置统一开启。

## 执行

在仓库根目录运行：

```bash
.dart-env/bin/python -m tools.run_hymotion_deep_probes
```

使用GPU0及127.0.0.1:8020，拒绝覆盖现有结果或占用已有端口，仅终止自己创建的进程组。可用`--only`选择尚未运行的配置，`--out`指定新的结果目录。其余现有服务不受影响。

主端点统一采用`/generate`二进制NPY、`use_cache=false`；文本特征缓存开启。日常5句×5时长×2种子，加日常5句3秒种子0，共55请求/配置。每个时长格n=10，P95是经验分位数，不是置信区间。输出NPY、原始JSONL、配置和启动状态，时间同时包含IPC/序列化/HTTP，不以缓存命中速率代替生成速率。

独立单进程探针`serve.hymotion_direct:app`只用于HY的stateless uncached NPY接口测速，需HY环境安装FastAPI/Uvicorn。它不替换原多后端入口；DiT/AR-DiT路径保留在原`serve.generate_server:app`。单进程与子进程同用Runtime、pack_chunks、NPY导出。

数值参考门槛：最大坐标分量误差1cm、RMS2mm、关节最大角差1度；符合该门槛仍不能代替日常视频人工验收。严格bitexact单独报告。所有采样器/精度探针失败时保留报告与默认关闭状态。

## 本轮实测摘要（2026-12-04）

主端点统一为NPY。基线2/4/6/8/12秒均值为0.5939/0.7547/0.8877/1.0573/1.3604秒。
严格FP32＋GPU后处理＋编译为0.3309/0.3403/0.3366/0.3447/0.3570秒；对应有效FPS约181/353/535/696/1009。
日常55条最大XYZ分量差1.20e-5m、最差单请求RMS2.14e-6m、最大角差0.00448度。另120条HumanML原句补测最大XYZ差3.59e-5m、RMS8.33e-6m、角差0.00536度。此为容差内近似等价，并非bitexact。
仅GPU后处理时日常最大XYZ差3.58e-7m、最大角差1.28e-5度，2/12秒均值0.4205/0.4432秒。无需编译，更低启动开销，可作为较保守的候选。
TF32、局部FP16（含缩放）、AB2 10/12步、Euler12及末段CFG均未通过本轮相对基线数值门槛。此处不据此断言所有失败配置的视觉质量均更差。单进程约省10ms，多档裁剪编译没有收益，不建议为此替换原入口。
完整逐项数据、经验P95、启动耗时和并列视频保存在`outputs/hymotion_deep_issue7_20261204/index.html`。负责人已确认方案及代码交付；现有生产进程未切换。不得将数值通过等同于全部动作语义/接地能力合格。

### 精度审计补充

上轮BF16路径只将motion_transformer参数和其autocast切换为BF16；上游噪声/ODE状态仍从FP32构建，RoPE常量表也未随普通module.to变成BF16。因此不能把上轮偏差直接归因为“Euler状态或RoPE常量表是BF16”。低精度网络预测经多步采样改变最终动作是观测事实，具体层级归因尚未证明。
本轮`HYMOTION_FP16_SCALE=1`是额外隔离探针：普通Linear输入按每token最大绝对值缩放，FP16 GEMM后回FP32再还原尺度并加FP32 bias，用以避免直接half转换的动态范围问题。它仍有FP16结果舍入，55条角误差超标，不默认开启。

## 已批准生产启动与回退

在下次维护重启时，先停止占用8018的旧实例，再运行以下命令；不要同时启动两份模型。本次提交不会自动重启服务。

```bash
cd /home/cxm2/data/motion-gen
HYMOTION_DEVICE=cuda:1 HYMOTION_STARTUP_TIMEOUT=900 \
HYMOTION_PREWARM_FILE=configs/hymotion/prewarm_daily.json \
bash serve/start_hymotion_production.sh
```

脚本默认：GPU后处理1、compile1、FP32、Euler16、CFG5、响应LRU1；强制裁剪off、精度strict、CFG tail0。首次编译/预热需要等待health成功（本轮约31–52秒，冷编译缓存可能更久）。通用Worker的compile仍是可选项，只有生产常驻脚本默认推荐开启。

回退到上一轮CPU后处理、不开编译（其他生产默认值保留）：

```bash
HYMOTION_GPU_POST=0 HYMOTION_TORCH_COMPILE=0 \
bash serve/start_hymotion_production.sh
```

复现实验脚本显式设置GPU后处理0作为旧基线，再按配置开关覆盖，避免新默认值污染原消融对照。
