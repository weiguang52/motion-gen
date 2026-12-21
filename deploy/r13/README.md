# R13 A 适配器与单请求服务

本目录随附研究版本 `r13_20261213` 实际使用的原始 `c720.npz`。R13 的控制逻辑复用 R10 A 的自训权重，R11 选择阶段为 b18。该文件包含 147 个状态张量，包含上游模块参数和缓冲区，可直接通过原始哈希校验。不要用重压缩版覆盖它。

## 校验权重

在仓库根目录用 Python 3 和 NumPy 执行。无需下载底模或启动 GPU。

```bash
python3 deploy/r13/weights.py
python3 deploy/r13/test_weights.py
```

## 在既有研究环境中启动

启动器与冻结推理目录分离。当前目录提供发布文件，运行时仍使用环境文件中 M 指向的独立干净检出，提交为 `c77c2a39f81efa7268caf18a783f95c94760f3d7`。不要把 M 指向发布分支。仓库不含 [HY-Motion-1.0-Lite](https://huggingface.co/tencent/HY-Motion-1.0-Lite) 底模、文本和人体模型、数据、上游训练记录及 N01 历史。新机器仅克隆本仓库无法启动推理。按各资源授权自行准备依赖。参见 [研究基线](https://github.com/weiguang52/motion-gen/blob/c77c2a39f81efa7268caf18a783f95c94760f3d7/docs/issue10_baseline.md)。

默认从 `$HOME/data/motion-gen/outputs/round14_natural_20261214/env.sh` 加载既有研究环境。可指定 MOTION_ROOT 和可信的 R13_ENV 绝对路径。该脚本会在当前 shell 中执行，请仅使用受信任的文件。

- 若研究环境中仅丢失 c720.npz，先运行 `bash deploy/r13/start.sh --restore`。只在已存在的对应训练目录中补齐缺失文件，遇到不同内容会拒绝覆盖。
- `--check` 只校验发布权重、实际运行时的文件、父级权重链、底模哈希及 N01，不启动推理。
- `--test` 仅监听本机 18001，可与 MDM 分开联调。使用 GPU 1，要求空闲显存超过 19,200 MiB，不能与工作台 R13 实例同时运行。

```bash
bash deploy/r13/start.sh --check
bash deploy/r13/start.sh --test
```

在另一终端验证，启动阶段需等待模型预热完成。

```bash
curl -fsS http://127.0.0.1:18001/health
curl -fsS http://127.0.0.1:18001/generate -H 'Content-Type: application/json' \
  -d '{"text":"A person raises their right hand and waves.","num_frames":90,"seed":12345}' \
  -o r13_3s.npy
```

## 正式切换

先结束测试进程。确认切换窗口并暂停上游请求后，若要复用原 MDM 的端口，可按以下顺序操作。默认只绑定回环地址。需要远程调用时在受控内网设置 R13_HOST 和 R13_PORT，服务无鉴权，切勿直接暴露到公网。

```bash
systemctl --user stop microtwen-t2m.service
bash deploy/r13/start.sh
```

健康接口的 variant 应为 `r13_20261213`。POST /generate 只接收单行 text（建议英文，最多 200 字符）、整数 num_frames（75、90、180，分别对应 2.5、3、6 秒）以及可选整数 seed（1 到 2147483646）。采用 N01 自然站姿、16 步、CFG 5，整段返回 30 FPS NPY。没有 MDM 会话和流式接口，不接受旧的 60 帧请求。忙时返回 429，参数错误返回 422。只解析可信来源的 NPY。

结束 R13 后可用 `systemctl --user start microtwen-t2m.service` 恢复 MDM。上述操作不改变开机自启策略。
