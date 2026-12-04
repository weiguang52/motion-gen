"""Assemble the DART integration acceptance report from measured artifacts."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args();root=args.root
 esc=lambda x:html.escape(str(x))
 sections=[];benchmarks={};all_checks=json.loads((root/'protocol_checks.json').read_text())
 for variant,log in [('babel','benchmark_babel.log'),('humanml3d','benchmark_hml.log')]:
  benchmarks[variant]=json.loads((root/log).read_text().split('\nSummary\n')[1])
  data=json.loads((root/variant/'metrics.json').read_text())
  cards=[]
  for row in data['actions']:
   name=row['id'];m=row['metrics'];r=np.load(root/variant/(name+'.npy'),allow_pickle=True).item();local=r['local_rot_mats'][0]
   angle=Rotation.from_matrix(local[:,12]@local[:,15]).as_euler('XYZ',degrees=True);span=np.ptp(angle,axis=0)
   diagnosis='待人工审核；指标不代表语义成功。'
   if name=='wave_left' and variant=='humanml3d':diagnosis='失败风险：右手相对躯干运动量显著大于左手，与挥左手不符。'
   if name=='seated_wave':diagnosis='失败：骨盆仍接近初始站立高度，未遵守坐地约束。'
   if name=='sit':diagnosis='出现下降，但低骨盆不等于地坐；需检查是否仍是悬空椅坐/蹲姿。'
   if name=='shake':diagnosis='摇头需人工核对：除左右旋转外存在明显其他轴运动。'
   cards.append(f'''<article data-variant="{variant}"><h3>{esc(row['chinese'])} · {variant}</h3><p class="prompt">{esc(row['text'])}</p><video controls preload="none" src="{variant}/{name}.mp4"></video><p>{esc(diagnosis)}</p><p class="small">{m['frames']}帧 / {m['fps']}fps；骨盆高度 {m['pelvis_height_min']:.2f}–{m['pelvis_height_max']:.2f}m；右/左手相对躯干路程 {m['right_hand_travel_relative_torso_m']:.2f}/{m['left_hand_travel_relative_torso_m']:.2f}m；颈+头 XYZ 欧拉角跨度 {span[0]:.1f}/{span[1]:.1f}/{span[2]:.1f}°（原生局部基）</p><a href="{variant}/{name}.npy">NPY</a></article>''')
  for name,title,description in [('continuous','15秒跨请求连续动作','每阶段3秒：站立→点头→挥右手→坐地→坐地挥手；同一session，不重置。'),('dynamic_timeline','动态文本时间线','texts数组，每条条件控制8帧；五阶段各12个primitive。30fps总16秒，20fps总24秒，按真实帧时钟播放。'),('floor_cycle','21秒地坐循环','坐地8秒→坐地挥手8秒→起立5秒。用于区分短时未完成与模型语义失败。')]:
   if (root/variant/(name+'.mp4')).exists():cards.append(f'<article data-variant="{variant}"><h3>{title} · {variant}</h3><p>{description}</p><video controls preload="none" src="{variant}/{name}.mp4"></video><a href="{variant}/{name}.npy">NPY</a></article>')
  boundary=data['sequence_boundaries'];jumps='；'.join(f"{x['stage']}: 骨盆{x['pelvis_jump_m']*1000:.1f}mm / 最大关节{x['max_joint_jump_m']*1000:.1f}mm" for x in boundary)
  sections.append(f'<h2>{variant} 动作审核</h2><p>跨请求边界：{esc(jumps)}。这是相邻帧位移，不能单独证明自然度合格。</p><div class="grid">'+''.join(cards)+'</div>')
 rows=[]
 for v,items in benchmarks.items():
  b=items[1];rows.append(f"<tr><td>{v}</td><td>{b['first_chunk_latency_s']['avg']:.3f}s / {b['first_chunk_latency_s']['p95']:.3f}s</td><td>{b['inter_chunk_latency_s']['avg']:.3f}s</td><td>{b['total_latency_s']['avg']:.3f}s</td><td>{b['equivalent_fps']['avg']:.1f}</td></tr>")
 header='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DART motion-gen 测试报告</title><style>body{font:16px/1.6 system-ui;margin:32px auto;padding:0 20px;max-width:1440px;color:#172033;background:#f3f5f9}h1,h2{color:#142d50}article,.box{background:white;border-radius:12px;padding:18px;margin:12px 0;box-shadow:0 2px 8px #dde2eb}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:16px}video{width:100%;background:#fff}.small{font-size:13px;color:#475569}.prompt{background:#eef2f7;padding:10px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #ccd4df}a{color:#075abb}select{padding:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere}.warn{border-left:5px solid #d97706}</style><h1>DART 适配 motion-gen：日常动作测试报告</h1><p>2026-12-04（北京时间） · GitHub motion-gen #2 · 本报告为软件与骨架推理验证，不是机器人实机验收。</p>'''
 summary='''<div class="box"><h2>结论</h2><p>已完成可选DART后端、真实增量NDJSON、会话续接、显式动态文本、20/30fps以及原生局部旋转导出。默认MDM路径保留，原有脏工作区未被回退。两套模型各12条3秒日常动作，另含15秒续接、动态时间线、21秒坐地循环。</p><p>14项单元/回归测试通过。真实HTTP验证了重置复现、整段/流式一致、11+5帧续接及输入校验；具体误差见下方原始JSON。采用10步DDPM、CFG=5、FP32、batch=1、固定种子0。性能为预热后本机回环HTTP，5次测量，不含冷启动，不代表网络部署或多种子质量评估。</p></div><div class="box warn"><h2>目前不能认为动作质量全面合格</h2><p>BABEL左右手指令区分优于本轮HumanML3D模型；HumanML3D挥左手样例主要动了右手。两套模型从站立直接要求坐地挥手时仍保持站立。单独坐下出现下降，但部分结果类似蹲姿/椅坐，不能用骨盆降低代替正确地坐。连续性指标较小不代表表达和姿态都正确。点头/摇头需结合头部局部旋转及视频审核。延长到坐地8秒→挥手8秒后，BABEL挥手阶段骨盆从约0.25m升至0.62m、双手运动量相近；HumanML3D升至约1.04m，未能稳定坐地挥右手。</p><p>视图直接使用导出XYZ，固定世界坐标，未逐帧贴地或平滑；蓝线为右臂。头部彩色轴由原生局部旋转经FK累积得到，用于补充22点骨架看不清头朝向的问题。</p><p>人体资产为服务器已有SMPL-X及AMASS SMPL-H兼容配置，并未核实为官方locked-head版本。SMPL-H采用全旋转矩阵、手指恒等姿态，不包含手指生成。现有ArmIK的朝向、颈头及fps约定仍需专门适配；缺少pinocchio的环境检查失败已记录，没有将离线骨架成功标为IK或实机成功。</p></div>'''
 evidence=f'''<div class="box"><h2>速度：每条3秒，5次，预热后</h2><table><tr><th>模型</th><th>首包均值 / P95</th><th>包间隔均值</th><th>整段流式耗时均值</th><th>等效生成fps</th></tr>{''.join(rows)}</table><p>一次性/generate数据及全部统计：<a href="benchmark_babel.log">BABEL日志</a> · <a href="benchmark_hml.log">HumanML3D日志</a>。</p></div><div class="box"><h2>可复核证据</h2><p><a href="regression.log">14项测试日志</a> · <a href="protocol_checks.json">真实协议检查</a> · <a href="downloaded_models.json">模型大小/SHA256</a> · <a href="babel/metrics.json">BABEL指标</a> · <a href="humanml3d/metrics.json">HML指标</a> · <a href="environment.txt">环境版本</a></p><details><summary>协议检查结果</summary><pre>{esc(json.dumps(all_checks,ensure_ascii=False,indent=2))}</pre></details></div>'''
 controls='''<label>筛选模型：<select id="variant"><option value="all">全部</option><option value="babel">BABEL / 30fps</option><option value="humanml3d">HumanML3D / 20fps</option></select></label>'''
 footer='''<div class="box"><h2>复现与后续</h2><p>服务端口：8012为BABEL，8013为HumanML3D，仅监听服务器回环。详细启动、导出字段、回退及资产差异见motion-gen/docs/DART_BACKEND.md。原始模型、数据集及训练仓库均未修改；本次代码未提交或推送。后续先补下游坐标/旋转适配和IK离线回放，再安排实机验收；DART本身的地坐保持及左右语义问题需另行评估，不能靠接口转换修好。</p></div><script>document.querySelector('#variant').onchange=e=>{for(const a of document.querySelectorAll('article'))a.style.display=e.target.value==='all'||a.dataset.variant===e.target.value?'':'none'}</script></html>'''
 (root/'index.html').write_text(header+summary+evidence+controls+''.join(sections)+footer)
 (root/'benchmark_summary.json').write_text(json.dumps(benchmarks,indent=2))
 print('REPORT_READY',root/'index.html')

if __name__=='__main__':main()
