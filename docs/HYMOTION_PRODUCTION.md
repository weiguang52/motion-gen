# 当前生产基线：HY-Motion-1.0-Lite 16步 + stateless LRU

负责人在issue #4确认本配置；issue #5人工审阅后不采用TACD替换。DART/TACD仅保留可选实验入口，未默认启用。原MDM/DiT/AR-DiT入口保留。

## 启动

服务器现有环境、官方HY源码/资产和文本编码器已部署时：

```bash
cd /home/cxm2/data/motion-gen
bash serve/start_hymotion_production.sh
```

前台运行，默认监听127.0.0.1:8018、cuda:1。后台运行示例：

```bash
mkdir -p outputs/hymotion_production
nohup bash serve/start_hymotion_production.sh \
  > outputs/hymotion_production/server.log 2>&1 < /dev/null &
```

不要在已有实例占用8018时重复启动。可通过MOTION_PORT、MOTION_HOST、HYMOTION_DEVICE、MOTION_SERVER_PYTHON覆盖监听与服务器Python；模型Python由HYMOTION_PYTHON指定。模型与代码路径见[HY部署说明](HYMOTION_LITE_BACKEND.md)。本仓库不包含模型权重、第三方HY源码、文本编码器或大型审核视频；初始化前必须准备已校验的本地资产。

生产脚本固定MOTION_BACKEND=hymotion_lite、HYMOTION_DEFAULT_STEPS=16；响应缓存默认MOTION_CACHE=1（可用环境0整体关闭），网格解码分批默认120帧。通用uvicorn入口未指定MOTION_BACKEND时仍走原MDM；不得把MDM默认改成未经请求的后端。

## 请求与默认值

```bash
curl -s http://127.0.0.1:8018/health
curl -s -D headers.txt http://127.0.0.1:8018/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"A person stands still and waves their right hand.","num_frames":90,"seed":10}' \
  -o results.npy
```

未给sampling_steps时解析为16；可显式50作为质量参考。缓存键使用解析后的步数，使省略默认16与显式16等价。num_frames=90即3秒/30fps；单条num_seeds=1，关闭提示词改写/时长预测，文本特征缓存默认关闭。

相同生成参数第二次请求响应头X-Motion-Cache=HIT；第一次MISS。请求use_cache=false强制BYPASS，进行真实测速时务必关闭响应缓存。缓存不重新生成，NPY里的模型耗时来自首次生成，不代表本次检索。默认64条/256MiB，参数MOTION_CACHE_ENTRIES/MOTION_CACHE_BYTES可调，重启清空。

## 协议与边界

输出motion[1,22,3,T]、fps=30、lengths、robot根位姿、头15/左腕20/右腕21局部矩阵、全部身体局部矩阵及原生rot6d/transl。使用HY自身归一化和列交错6D旋转布局，固定SMPL-H顺序骨架FK后加入一次平移；手指补齐不代表预测了手指。

/generate_stream仍为整段完成后一个NDJSON包，不是AR实时首帧；不支持prefix或动态texts。响应缓存仅/generate可用，MDM/DART状态会话不使用此缓存。保留官方平滑与整段网格地面对齐，不把网格分批误称分段采样。不得将骨架视频验收等同于机器人IK/接触/实机验收。

## 测试与回退

```bash
.dart-env/bin/python -m unittest discover -s tests
```

单元/协议测试不需要大模型；真实质量/耗时报告由issue #4/#5记录。启动健康信息应包含backend=hymotion_lite、default_sampling_steps=16、response_cache_default=true。回退时停止该服务并使用之前明确指定的后端启动命令，模型与旧数据保持原状。

工程提速、文本缓存、可选compile及字典预热见[性能说明](HYMOTION_PERFORMANCE.md)。BF16和compile不默认启用。
