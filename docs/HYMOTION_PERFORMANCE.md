# HY16 工程提速（issue #6）

基于d48e63b，保留原HY-Motion-1.0-Lite权重、16步、CFG5、30fps、官方平滑与整段网格最低Y接地。训练项目和原始数据不变。旧8018进程留作运行对照；实验使用独立8020，不把BF16近似或缓存命中冒称严格无损。

## 开关与回退

生产启动脚本仍为：

```bash
bash serve/start_hymotion_production.sh
```

工程默认值：

|变量|默认|用途|
|---|---|---|
|HYMOTION_TEXT_CACHE|1|精确文本特征LRU；换seed/响应BYPASS时仍可命中|
|HYMOTION_TEXT_CACHE_ENTRIES|64|每个worker独立的特征条目上限|
|HYMOTION_FAST_FLOOR|1|52骨架＋24256顶点Y蒙皮，保持原全片网格最低值|
|HYMOTION_ROPE_DEVICE_CACHE|1|将未注册buffer的CPU RoPE常量原样搬到GPU一次|
|HYMOTION_IPC|npz|本地worker二进制传输，长度/容量检查、禁止object/pickle|
|HYMOTION_DTYPE|fp32|bf16仅为数值候选，不因更快就启用|
|HYMOTION_TORCH_COMPILE|0|可选1，启动完成预热后才就绪|
|HYMOTION_COMPILE_MODE|reduce-overhead|尝试CUDA Graph；须检查实际记录而非只看开关|
|HYMOTION_COMPILE_PROFILE|1|第二次编译预热记录cudaGraphLaunch次数|
|HYMOTION_PREWARM_FILE|未设置|可选生成响应LRU预填充列表|

HYMOTION_FAST_FLOOR=0可恢复上游完整网格解码；HYMOTION_IPC=json恢复文本IPC；HYMOTION_TEXT_CACHE=0关闭特征缓存；HYMOTION_ROPE_DEVICE_CACHE=0恢复逐次CPU表搬运。每请求重复完整Mesh对照已移到启动自检，不因关闭快速floor而重复执行。外部/generate NPY与/generate_stream JSON协议保持不变。

轻量floor不是用关节最低点替代皮肤最低点。服务内专用解码代理只返回每帧最低顶点Y的内部约简缓冲及真实关节点；它不提供完整mesh顶点，不能挪作网格导出器使用。最终接地仍为全片统一偏移，原旋转/平移平滑不变。启动时与实际上游完整LBS比较floor/关节及22关节FK，超阈值拒绝就绪。

## compile / BF16

```bash
HYMOTION_TORCH_COMPILE=1 HYMOTION_STARTUP_TIMEOUT=900 \
bash serve/start_hymotion_production.sh
```

须同时保持GPU RoPE缓存；上游CPU常量会使CUDA Graph被跳过，即使torch.compile已经生成内核。记录unique_graphs、generated_kernels与实际profiled_cuda_graph_launches，不能只凭开关宣称Graph生效。编译与两次预热成本计入初始化，不计入单条稳定推理。编译缓存默认放数据盘outputs/hymotion_compile_cache。

BF16会改变数值，当前对照发现大于预设容差的轨迹差异，因此不作为默认；生产脚本固定FP32，避免继承环境误启用；HYMOTION_DTYPE=bf16仅可通过通用uvicorn实验入口复现实验。FP32 compile也可能因融合产生微小数值偏差，应按报告单列，严格逐位一致要求下保持compile=0。未启用未经验证的TF32精度放宽。

## 可选响应字典预热

```bash
HYMOTION_PREWARM_FILE=configs/hymotion/prewarm_daily.json \
bash serve/start_hymotion_production.sh
```

列表为JSON数组，每项只允许text、num_frames或motion_length、seed、sampling_steps、guidance_scale。默认seed0/CFG5/16步统一解析，省略默认值和显式默认值共用键。完整列表先校验，限制32项及实际LRU容量，不允许默默逐出前面的预热项。预填充发生在服务就绪之前；耗时单独记在health.prewarm_s，不冒称冷启动零成本。客户端提示词/时长/seed等必须与预热项相同，首次请求才会HIT。

## 对照与证据

```bash
.dart-env/bin/python -m unittest discover -s tests
.dart-env/bin/python -m serve.benchmark_hymotion_perf --paired \
  --label fp32_opt --out outputs/hymotion_perf_new
```

脚本要求基线8018与候选8020已常驻。137条固定组合/版本：HumanML8原句×5时长×3种子，以及日常5原句×3种子和2个4秒探针。主口径NDJSON整段接收，响应LRU完全不参与；预定子集另测/generate use_cache=false二进制NPY，分表统计。文本特征命中/未命中、初始化、编译成本单独报告。基线和候选分别使用两张同型号RTX4090，串行采样。

本轮冻结门槛：严格FP32工程XYZ最大1e-5m/RMS1e-6m且原生旋转逐位一致；BF16/compile候选最大1cm/RMS2mm/最大旋转角差1°，还需固定视频检查。数值或视觉不达标的候选不默认上线。数据与报告留在outputs/hymotion_perf_issue6_20261204，不提交大资产。

复现脚本直接读取本地HumanML texts（可用--texts指定），不再依赖未提交的历史输出清单。串行候选脚本需显式--initial_candidate_pid指定自己启动的8020实例，并使用--out选择实验目录；拒绝已有结果或端口占用，不使用固定PID。
