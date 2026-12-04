"""Build the HY Lite speed/quality report from real HTTP and FK evidence."""
import argparse,html,json
from pathlib import Path
import numpy as np


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
 rows=[json.loads(line) for line in (root/'audit/results.jsonl').read_text().splitlines()];esc=lambda x:html.escape(str(x));summary={};speed=[];quality=[];cards=[]
 for steps in [50,16,8]:
  group=[r for r in rows if r['steps']==steps and r['frames']==90]
  def stats(values):return dict(mean=float(np.mean(values)),p50=float(np.median(values)),p95=float(np.percentile(values,95)),min=float(np.min(values)),max=float(np.max(values)))
  s=dict(n=len(group),aits_model_s=stats([r['meta']['aits_model_s'] for r in group]),worker_total_s=stats([r['meta']['worker_total_s'] for r in group]),http_total_s=stats([r['timing']['total_s'] for r in group]),text_encode_s=stats([r['meta']['text_encode_s'] for r in group]),fk_max_abs_m=max(r['meta']['fk_reference_max_abs_m'] for r in group))
  summary[str(steps)]=s
  speed.append(f"<tr><td>{steps}</td><td>{s['aits_model_s']['mean']:.3f}s</td><td>{s['worker_total_s']['mean']:.3f}s</td><td>{s['http_total_s']['mean']:.3f}s</td><td>{s['http_total_s']['p95']:.3f}s</td><td>{s['text_encode_s']['mean']:.3f}s</td></tr>")
  for action in ['nod','wave_right','wave_left','sit','seated_wave']:
   values=[r for r in group if r['action']==action]
   if action in ['wave_right','wave_left','seated_wave']:diagnostic=f"指定侧几何检查 {sum(r['metrics']['side_geometry']['success'] for r in values)}/3"
   elif action=='nod':
    angles=[r['metrics']['neck_head_xyz_range_deg'][0] for r in values];diagnostic=f"颈+头局部X转角跨度 {min(angles):.1f}–{max(angles):.1f}°"
   else:diagnostic='骨盆末帧高度 '+', '.join(f"{r['metrics']['pelvis_end_m']:.2f}" for r in values)+'m；仅高度不能判定地坐'
   quality.append(f"<tr><td>{steps}</td><td>{esc(values[0]['chinese'])}</td><td>{esc(diagnostic)}</td></tr>")
 for row in rows:
  m=row['metrics'];meta=row['meta'];angles=m['neck_head_xyz_range_deg'];side=m.get('side_geometry',{}).get('success','不适用')
  cards.append(f'''<article data-steps="{row['steps']}" data-action="{row['action']}"><h3>{esc(row['chinese'])} · {row['steps']}步 · seed{row['seed']} · {row['frames']/30:g}秒</h3><p class="prompt">{esc(row['text'])}</p><video controls preload="none" src="audit/{row['id']}.mp4"></video><p>HTTP总耗时 {row['timing']['total_s']:.3f}s；模型AITS {meta['aits_model_s']:.3f}s；实际前向调用 {meta['model_forward_calls']}次。</p><p class="small">指定侧几何检查：{side}。骨盆起/末 {m['pelvis_start_m']:.2f}/{m['pelvis_end_m']:.2f}m；颈头XYZ跨度 {angles[0]:.1f}/{angles[1]:.1f}/{angles[2]:.1f}°。指标不是完整语义/自然度评分。</p><a href="audit/{row['id']}.npy">motion-gen NPY</a> · <a href="audit/{row['id']}_native.npz">原生rot6d/trans NPZ</a></article>''')
 config=json.loads((root/'audit/frozen_config.json').read_text());startup=config['service_health']['startup_s']
 header='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HY-Motion Lite 日常动作测试</title><style>body{font:16px/1.65 system-ui;margin:30px auto;padding:0 20px;max-width:1450px;background:#f4f6fa;color:#172033}section,article{background:#fff;padding:18px;border-radius:12px;margin:14px 0}h1,h2{color:#163e68}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #d1d9e4}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:14px}video{width:100%}.small{font-size:13px;color:#475569}.prompt{background:#eef3f9;padding:8px}.warning{border-left:5px solid #d97706}a{color:#075abb}select{padding:8px;margin-right:12px}code{overflow-wrap:anywhere}pre{white-space:pre-wrap}</style><h1>HY-Motion-1.0-Lite：50 / 16 / 8步测试报告</h1><p>2026-12-04 · motion-gen issue #4 · 0.46B Lite · 本阶段不含IK与实机。</p>'''
 conclusion='''<section><h2>结论与建议</h2><p>已接入可选hymotion_lite后端。固定五条原始提示词、三种子、三档步数共45条3秒动作，另6条4秒坐姿探针，全部51条成功生成并保存XYZ、原生头/腕旋转及NPY/NPZ。35项单元/回归测试通过。</p><p>本轮左右站立挥手及地坐挥右手，三档步数各三种子均通过指定侧几何检查；地坐挥手的骨盆起末约0.17–0.20m，抽帧中未见DART那样重新站起。样本很小，不能当作普遍准确率或长时保持保证。</p><p><b>建议先用16步做日常动作审核，50步保留为质量参考。</b>8步虽更快，但点头明显减弱：局部X跨度约3.2–12.1°，16步13.6–30.5°，50步15.0–40.0°；8步坐下片段开头悬空偏高更明显。不建议只因8步快就用于微动作要求。</p></section>'''
 methods=f'''<section><h2>真实耗时口径</h2><p>下表每档15次（五动作×三种子），固定90帧/30fps；每次num_seeds=1。文本改写与时长预测始终关闭，文本特征缓存也关闭，约0.06秒的Qwen/CLIP编码计入每次AITS。模型已常驻，worker本次进程初始化另耗时{startup:.2f}秒，不计入单条推理。</p><table><tr><th>步数</th><th>模型AITS均值</th><th>含适配/FK核验均值</th><th>HTTP整段均值</th><th>HTTP P95</th><th>文本编码均值</th></tr>{''.join(speed)}</table><p>模型AITS含文本编码、采样和官方解码后处理；HTTP包含适配、序列化及本机回环传输。/generate_stream只在整段完成后输出一个包，首包就是整段等待，不能同DART首8帧延迟直接混比。8/16步是同一原生权重减Euler步数，未使用蒸馏模型；每条的实际网络调用数已核实与步数相等。</p></section>'''
 geometry='''<section class="warning"><h2>导出与验收边界</h2><p>当前官方解码路径预测22个身体旋转，52关节固定SMPL-H顺序骨架会补齐手指；本适配没有把补齐手指称为模型预测。HY的6D旋转为前两列交错展开，与DART布局不同，已单独转换。XYZ用官方固定骨架FK后加入一次全局平移，未直接使用遗漏平移的上游keypoints3d。</p><p>51个结果均验证帧数、30fps、有限值、旋转正交性、头15/腕20与21索引及FK一致性。motion为[1,22,3,T]，旋转为[1,T,3,3]，原生rot6d和trans另保存NPZ。使用HY自身的归一化与解码，没有套用HumanML263的Mean/Std。固定骨架不等于重新估计了人体shape。</p><p>保留官方SLERP、Savitzky-Golay以及整段统一地面对齐，三档配置完全相同；没有额外逐帧贴地、时间拉伸或修姿。视频只用于骨架审阅，不代表接触/平衡或机器人可执行性。本轮仅3–4秒、三种子，尚未验证8秒保持或跨请求续接；HY服务不支持prefix和动态texts，明确拒绝相关请求。</p><p><a href="verification.json">数据核验</a> · <a href="unit.log">35项单元/回归</a> · <a href="download_manifest.json">权重来源与SHA256</a> · <a href="audit/frozen_config.json">冻结配置</a> · <a href="audit/results.jsonl">全部逐次原始指标</a> · <a href="audit/warmups.json">预热/文本编码记录</a></p></section>'''
 diag='<section><h2>三种子诊断摘要</h2><table><tr><th>步数</th><th>动作</th><th>诊断</th></tr>'+''.join(quality)+'</table><p>指定侧几何检查基于相对肩部路程与高度，不评定挥手次数、节奏或完整自然度。点头角度为颈+头相对胸部的XYZ欧拉角跨度，仅作为诊断。</p></section>'
 controls='''<section><label>步数 <select id="steps"><option value="all">全部</option><option>50</option><option>16</option><option>8</option></select></label><label>动作 <select id="action"><option value="all">全部</option><option value="nod">站立点头</option><option value="wave_right">挥右手</option><option value="wave_left">挥左手</option><option value="sit">站到地坐</option><option value="seated_wave">地坐挥右手</option></select></label><p>所有51段均可审阅；蓝线为右臂，头部彩色轴显示局部旋转累积后的朝向。按原始30fps播放，不为展示改变速度。</p></section>'''
 footer='''<section><h2>使用</h2><p>可选MOTION_BACKEND=hymotion_lite；本阶段服务已部署，默认50步。请求显式sampling_steps=16可试折中配置，num_frames=90表示3秒。原MDM默认和DART后端保留。启动、字段、已知限制和回退说明见motion-gen/docs/HYMOTION_LITE_BACKEND.md；本次代码未提交推送。</p><p>模型与报告留在服务器数据盘，未复制训练集到本地；本报告链接依赖本机SSH转发。请结合全视频判断自然度，抽帧观察不替代全面人工评分。</p></section><script>function filter(){let s=document.querySelector('#steps').value,a=document.querySelector('#action').value;for(let card of document.querySelectorAll('article'))card.style.display=(s==='all'||card.dataset.steps===s)&&(a==='all'||card.dataset.action===a)?'':'none'}document.querySelector('#steps').onchange=filter;document.querySelector('#action').onchange=filter;</script></html>'''
 (root/'summary.json').write_text(json.dumps(summary,indent=2))
 (root/'index.html').write_text(header+conclusion+methods+geometry+diag+controls+'<div class="grid">'+''.join(cards)+'</div>'+footer)
 print('HY_REPORT_READY',len(cards))

if __name__=='__main__':main()
