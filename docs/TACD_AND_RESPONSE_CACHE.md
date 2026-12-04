# TACD 8步蒸馏后端与动作响应缓存（issue #5）

## 模型与独立服务

保留HY-Motion-Lite 16步基线及原MDM/DART后端。新增`MOTION_BACKEND=tacd_hymotion_lite`，8步蒸馏，BF16，30fps，20–360帧。官方TACD revision `43b88f0994574af5d8adf8de96167b7ea362befe`；模型1860205028字节，SHA256 `841ea2ad54d11589df2c6ba4d37d19c3ced4c57e61468defd008013cddc8ec63`。

匹配Qwen3-0.6B revision `c1899de289a04d12100db370d81485cdf75e47ca`，权重1503300328字节、SHA256 `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b`。复用CLIP revision `32bd64288804d66eefd0ccbe215aa642df71cc41`。不能把基线Qwen3-8B特征直接送入蒸馏模型。

受限模型访问已认证验证；必要文件已下载、审阅和校验。运行时只读本地文件，HF离线；trust_remote_code对应固定本地源码，不在服务启动时执行未知新版本。不保存HF凭据。下载和校验记录在`outputs/tacd_issue5_20261204/asset_manifest.json`；本机临时文件已清理。

```bash
cd /home/cxm2/data/motion-gen
MOTION_BACKEND=tacd_hymotion_lite TACD_DEVICE=cuda:0 \
.dart-env/bin/python -m uvicorn serve.generate_server:app --host 127.0.0.1 --port 8019
```

可配置`TACD_PYTHON`、`TACD_MODEL_DIR`、`TACD_LLM_DIR`、`TACD_CLIP_DIR`及`TACD_WORKER_LOG`。默认复用hymotion Python环境，模型在`vendor/tacd_assets`。关闭服务8019即可回退，不修改默认后端或HY8018。

## 导出与推理语义

直接保留官方`out.joints`，通过独立FK核验后输出`motion[1,22,3,T]`。根位置已经等于`out.transl`，不能再叠加template[0]或重复添加translation。6D为前两列交错展开，头15、左腕20、右腕21。导出原生rot6d、全部局部矩阵、global_orient、transl及robot根字段，维持现有协议。

不调用52关节网格解码。TACD官方路径不平滑、不做地面对齐；HY原生路径仍保留这些后处理。测试比较实际部署管线，不是仅降步数的严格消融。TACD按目标帧数生成，HY当前核心固定360帧再使用有效长度。两者均整段完成后返回；stream只包装单个NDJSON包，不支持prefix或动态texts，显式续接拒绝400。TACD只接受8步，不静默忽略16步等请求。

## 有界响应缓存

仅stateless HY-Lite/TACD的`POST /generate`支持，默认关闭。请求`use_cache=true`开启，或环境`MOTION_CACHE=1`提供默认；请求false强制绕过。`X-Motion-Cache`为MISS/HIT/BYPASS/SKIP_CAPACITY。

```json
{"text":"A person stands still and waves their right hand.","num_frames":60,"sampling_steps":8,"seed":10,"use_cache":true}
```

缓存保存不可变NPY字节，原始推理meta不变；命中时meta计时仍来自首次生成，不代表本次检索延迟。客户端应测本次HTTP并读取状态头。键覆盖后端、精确文本、时长、seed、步数、CFG及全部生成选项；不合并大小写/空格。仅排除无效的stateless session/reset字段及缓存开关。每进程/模型实例隔离，重启清空，不支持热换权重。

容量默认64条/256MiB，`MOTION_CACHE_ENTRIES`与`MOTION_CACHE_BYTES`可调；LRU淘汰，超大项跳过，失败不缓存，不写共享磁盘。并发同键只填充一次，全局锁保守串行；未做并发吞吐验收。状态型MDM/DART和stream不接受显式use_cache，避免跳过会话更新。请求先校验后查缓存。

## 复现测试与报告

```bash
.dart-env/bin/python -m unittest discover -s tests
.dart-env/bin/python -m serve.benchmark_tacd_compare --out outputs/tacd_compare_new
.dart-env/bin/python -m tools.render_tacd_compare outputs/tacd_compare_new
.dart-env/bin/python -m tools.report_tacd_compare outputs/tacd_compare_new
.dart-env/bin/python -m tools.verify_tacd_compare outputs/tacd_compare_new
.dart-env/bin/python -m tools.benchmark_motion_cache --url http://127.0.0.1:8019 \
  --sampling_steps 8 --out outputs/cache_tacd_new
```

完整比较274次：8条HumanML原句×5时长×3种子×2模型，5条日常原句×3种子×2模型，补两个4秒坐姿seed0探针×2模型。两个常驻RTX4090服务逐对交替，关闭文本/动作缓存。预定视频82段：全部日常样本和HumanML seed10的2/6/12秒两版本，其余NPY完整保留。缓存测试需空缓存，单独统计，不算作模型生成吞吐。

结果位于`outputs/tacd_issue5_20261204/comparison_v1`；缓存原始逐次记录在`cache_tacd`。本阶段不接IK或实机，不将几何/高度指标冒称完整语义、接触或自然度评分。代码未提交推送。

本轮质量观察：站立左右挥手指定侧各3/3通过；点头颈头X跨度40.9–82.5°，高于HY16的13.6–30.5°。地坐挥手指定侧2/3通过（HY16为3/3），固定seed2抽帧出现椅坐样姿态；站到坐固定seed1首帧已低位，缺少站立下降过程。现阶段保留HY16为质量基线，TACD仅作为速度备选；不能因完整返回帧数就认定动作符合文本。
