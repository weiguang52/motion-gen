# motion_reference_v1 · 四文件交付

入口为 [round1/contract.py](../round1/contract.py)。每个目录恰好有三个 NPZ 和一份 JSON。所有数组用 `np.load(..., allow_pickle=False)` 打开。拒绝对象数组、非有限值、未定义字段、缺项、校验和错误和额外文件。源文件不得使用不可信的 Pickle。模型权重文件与交付包分开管理。

```bash
python -m round1.contract "$R/bundle" --native "$NATIVE" --id "$SID"
python -m round1.contract "$R/bundle"
python -m round1.contract "$R/bundle" --require-robot
```

第一个命令从已核验的原生数据生成诊断包。未完成机器人重定向时，最后一个命令应拒绝。训练入口不读取此诊断包。

## 1. human_motion.npz

T 为人体帧数，Y 向上、右手系，位置为米，旋转使用列向量左乘。模型为中性零体型，22 关节顺序见 [codec.JOINTS](../round1/codec.py)。

| 字段 | 数值约束 |
|---|---|
| fps、time_s | 30 Hz 标量、从零开始的 [T] 秒时间轴 |
| pelvis_world_m、smpl_trans_m | 各 [T,3]。骨盆等于平移加静止骨盆 |
| root_R_world、body_R_parent | 根 [T,3,3]、身体 [T,21,3,3]，正交且行列式为 +1 |
| joints_fk_m、rest_joints_m | [T,22,3] 和 [22,3]，重算最大点差 <0.1 mm |
| joint_names、parents | Unicode 与有符号整型 [22]，根父关节为 −1 |
| rotation_valid | 布尔 [T,22]。源旋转具备可用数值不代表人体真值或无遮挡 |

## 2. contacts.npz

time_s 必须与人体同步。sites 按左踝、左脚、右踝、右脚、左腕、右腕、骨盆、左膝、右膝排列。K 为 9。四个足部关节的候选采用绝对高度 ≤0.08 m 且速度 ≤0.20 m/s，其他点缺证据时保持未知。几何候选不得充当测力或承重标签。

- candidate 与 reviewed_label 均为有符号整数 [T,K]。−1 表示未知，0 表示无接触，1 表示接触。valid 为布尔矩阵，只在已复核标签非负处为真。confidence 同形状，未知为 −1，其余在 [0,1]。
- support_state 为有符号整数 [T]，未知为 −1，其他值索引 manifest 的 support_codes。提供审核标签须记录审核人。
- events_json 为 Unicode 标量，存储 JSON 列表。每个事件用 start_s、end_s 标识半开区间，另有 start_support、end_support、part、side、order、text 和 source。无需第五个文件。未知事件用空列表表达。

## 3. robot_ref.npz

若 available 为假，只允许另有 reason。空参考不创建虚构的根位姿、关节角或接触。若为真，必须另有 urdf_sha256、fps、time_s、joint_names、body_names、foot_sites。机器人使用独立采样时钟，时长与人体末帧相差不超过一个机器人周期。Z 向上，右手系，米、弧度和秒，四元数 wxyz 单位化且符号连续。

| 字段 | 形状 |
|---|---|
| base_pos_w、base_quat_wxyz | [N,3]、[N,4] |
| q、dq | [N,D]，D 是实际关节数 |
| body_pos_w、body_quat_wxyz | [N,L,3]、[N,L,4]，L 是导出连杆数 |
| body_vel_w、body_omega_w | [N,L,3]，分别为线速度和角速度 |
| foot_points_w、foot_contact、foot_valid | [N,Kᵣ,3]、[N,Kᵣ]、[N,Kᵣ]。至少四个机器人足底点，接触和有效位使用同样的未知语义 |
| tracking_weight、tracking_valid | [N,L]。非负权重，无效处必须为零 |

只有目标机器人 URDF 重定向、FK 和足底采样之后才填真实参考。本轮 schema 只做结构与数值校验，不证明机器人姿态可执行。锁脚、关节限位、碰撞与仿真需独立检查。

## 4. manifest.json

[机器可读 JSON Schema](../round1/manifest.schema.json) 定义版本、坐标、帧率、帧数、骨架指纹、来源、许可、划分、接触方法、审核人、机器人可用性及三份文件的 SHA-256。JSON Schema 只校验结构，数值、数组和血缘校验须运行命令。

原生记录保存源 sample_id、source、两数组摘要、原始帧率、每帧源时间和帧号、正逆刚体变换。生成记录用 generated 划分，保存模型与统计摘要、文本、seed 和采样配置。评测专用前缀、真实 GT、生成输出和机器人参考不得混为同一类训练证据。
