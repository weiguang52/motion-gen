"""HumanML caption duration/step speed report. FPS means useful output throughput."""
import argparse,csv,html,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def selected(row):
 return row['success'] and row['seed']==10 and (row['steps']==16 or (row['source_id'] in ['000009','005804'] and row['duration_s'] in [2,12]))


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root;rows=[json.loads(line) for line in (root/'audit/results.jsonl').read_text().splitlines()];assert len(rows)==360,len(rows)
 config=json.loads((root/'audit/frozen_config.json').read_text());groups=[];table=[];esc=lambda s:html.escape(str(s))
 for duration in config['durations_s']:
  for steps in config['steps']:
   group=[r for r in rows if r['duration_s']==duration and r['steps']==steps];good=[r for r in group if r['success']];times=np.array([r['timing']['total_s'] for r in good]);assert len(group)==24
   stats=dict(duration_s=duration,steps=steps,success=len(good),total=len(group),http_mean_s=float(times.mean()),http_p50_s=float(np.median(times)),http_p95_s=float(np.percentile(times,95)),model_aits_mean_s=float(np.mean([r['meta']['aits_model_s'] for r in good])),generated_fps=sum(r['frames'] for r in good)/times.sum(),realtime_multiple=sum(r['duration_s'] for r in good)/times.sum(),rtf=float(times.mean()/duration),slower_than_target=int(sum(t>duration for t in times)))
   groups.append(stats)
   table.append(f"<tr><td>{duration}s</td><td>{steps}</td><td>{len(good)}/24</td><td>{stats['http_mean_s']:.3f}s</td><td>{stats['http_p50_s']:.3f}s</td><td>{stats['http_p95_s']:.3f}s</td><td>{stats['model_aits_mean_s']:.3f}s</td><td>{stats['generated_fps']:.1f}</td><td>{stats['realtime_multiple']:.2f}×</td><td>{stats['slower_than_target']}/24</td></tr>")
 (root/'summary.json').write_text(json.dumps(groups,indent=2))
 with (root/'results.csv').open('w',newline='',encoding='utf-8-sig') as file:
  fields=['id','source_id','caption','duration_s','steps','seed','success','http_s','model_aits_s','frames','generated_fps','realtime_multiple','rtf','error'];writer=csv.DictWriter(file,fieldnames=fields);writer.writeheader()
  for r in rows:writer.writerow({**{k:r.get(k,'') for k in fields if k not in ['http_s','model_aits_s']},'http_s':r.get('timing',{}).get('total_s',''),'model_aits_s':r.get('meta',{}).get('aits_model_s','')})
 fig,axes=plt.subplots(1,2,figsize=(12,4),dpi=150)
 for steps in config['steps']:
  data=[r for r in groups if r['steps']==steps]
  axes[0].plot([r['duration_s'] for r in data],[r['http_mean_s'] for r in data],'o-',label=f'{steps} steps')
  axes[1].plot([r['duration_s'] for r in data],[r['generated_fps'] for r in data],'o-',label=f'{steps} steps')
 axes[0].set(xlabel='Requested motion duration (s)',ylabel='Mean HTTP time (s)',title='Whole-sequence latency, n=24 per cell')
 axes[1].set(xlabel='Requested motion duration (s)',ylabel='Useful generated frames / HTTP second',title='Output throughput; playback remains 30 fps')
 for ax in axes:ax.grid(alpha=.25);ax.legend()
 fig.tight_layout();fig.savefig(root/'speed.png');fig.savefig(root/'speed.svg');plt.close(fig)
 prompts=[]
 for r in config['prompts']:prompts.append(f"<tr><td>{r['source_id']}:{r['line_number']}</td><td>{esc(r['caption'])}</td><td>{esc(r['chinese'])}</td></tr>")
 cards=[]
 for r in rows:
  if not selected(r):continue
  cards.append(f'''<article data-duration="{r['duration_s']}" data-source="{r['source_id']}"><h3>{esc(r['chinese'])} · {r['duration_s']}秒 · {r['steps']}步 · seed{r['seed']}</h3><p>{esc(r['caption'])}</p><video controls preload="none" src="audit/{r['id']}.mp4"></video><p>HTTP {r['timing']['total_s']:.3f}s；有效生成 {r['generated_fps']:.1f}帧/秒；{r['realtime_multiple']:.2f}×实时。输出{r['frames']}帧，播放30fps。</p><a href="audit/{r['id']}.npy">原始NPY</a></article>''')
 individual=[]
 for r in rows:individual.append(f"<tr><td>{r['id']}</td><td>{r['success']}</td><td>{r.get('timing',{}).get('total_s','')}</td><td><a href='audit/{r['id']}.npy'>NPY</a></td></tr>" if r['success'] else f"<tr><td>{r['id']}</td><td>失败</td><td colspan='2'>{esc(r['error'])}</td></tr>")
 best=[g for g in groups if g['steps']==16];headline='；'.join(f"{g['duration_s']}秒→{g['http_mean_s']:.2f}秒 / {g['generated_fps']:.1f}fps / {g['realtime_multiple']:.2f}×" for g in best)
 header='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HumanML3D 提示词：HY Lite时长与生成速率</title><style>body{font:16px/1.6 system-ui;max-width:1480px;margin:30px auto;padding:0 20px;background:#f4f6fa;color:#172033}section,article{background:#fff;border-radius:12px;padding:18px;margin:14px 0}h1,h2{color:#173d68}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #d1d9e4;padding:7px}a{color:#075abb}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:12px}video{width:100%}img{max-width:100%}.warn{border-left:5px solid #d97706}select{padding:8px}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style><h1>HumanML3D 原始提示词：不同时长的真实生成速率</h1><p>2026-12-04 · HY-Motion-1.0-Lite · motion-gen issue #4 延伸测试</p>'''
 intro=f'''<section><h2>范围与结果口径</h2><p>8条真实HumanML3D原始caption，每条使用3种子（10/20/30）、5种目标时长（2/4/6/8/12秒）、3档步数（50/16/8），共360次单样本请求。每个时长/步数组合24次。正式测试成功 {sum(r['success'] for r in rows)}/360；原训练文件只读，caption未改写。</p><p>16步摘要：{headline}。</p><p><b>有效生成帧率=实际输出帧数/HTTP耗时；实时倍率=目标动作秒数/HTTP耗时。</b>两者不是播放速度，所有视频固定30fps。HTTP计入文本编码、模型生成、解码、FK核验、序列化及接收JSON；不含保存NPY和渲染视频。模型已常驻，LLM改写、时长估计、文本特征缓存关闭，每次num_seeds=1。</p><p>成功仅指完整数据返回并通过格式检查，不等于动作语义或自然度验收。HumanML3D提示词可能出现在训练来源中，本报告不把它们当独立泛化集。</p></section>'''
 speed='<section><h2>速度：每格24次，完整结果</h2><table><tr><th>目标时长</th><th>步数</th><th>成功</th><th>HTTP均值</th><th>P50</th><th>P95</th><th>模型AITS均值</th><th>有效生成帧/秒</th><th>实时倍率</th><th>耗时超目标时长</th></tr>'+''.join(table)+'</table><p>聚合帧率按总帧数/总耗时计算，倍率同理；未采用单次fps的算术平均。P95是本轮经验分位数。失败不进入正常耗时均值，但在成功分母及逐条结果中保留。</p><img src="speed.png" alt="时长与延迟、有效生成速率曲线"></section>'
 note='''<section class="warn"><h2>如何理解长动作更高的帧率</h2><p>现有上游核心始终采样360帧张量，通过有效长度掩码控制输出。2秒与12秒并非相差6倍核心扩散工作量；输出变长主要增加解码、FK和数据传输，因此长动作的有效生成fps可能更高。这不是播放加速，也不代表每帧即时生成。当前仍是整段完成后返回，实时倍率大于1不等于可提前播放首帧。</p><h2>12秒显存预检与处理</h2><p>原始未分批网格LBS在360帧预检中出现显存不足，该失败已保留，不混入正常测速。随后仅把逐帧独立的网格解码分为120帧一批，保持完整采样、原始时长、时序平滑和整段一次地面对齐。CPU上真实360帧网格/关节/地面最小值对照逐位一致；GPU旧90/120帧回归误差0，GPU360帧完整返回。本轮所有正式结果使用相同分批版本，未拼接独立动作或复制帧。</p><p>报告只覆盖一次性生成到12秒，不声称prefix续接或机器人可执行。动作多阶段叙事是否在不同目标时长中完整实现，需看视频，不能按帧数判定。</p><p><a href="preflight.log">失败预检</a> · <a href="unbatched_oom_excerpt.txt">显存错误节选</a> · <a href="mesh_equivalence.json">真实网格分批等价性</a> · <a href="postbatch_preflight.json">GPU短片段回归/12秒预检</a> · <a href="unit.log">37项测试</a> · <a href="verification.json">正式样本核验</a></p></section>'''
 sources='<section><h2>原始提示词与中文说明</h2><table><tr><th>来源ID:行号</th><th>原始英文</th><th>中文说明</th></tr>'+''.join(prompts)+'</table><p><a href="audit/frozen_config.json">配置、原行及源文件SHA256</a> · <a href="results.csv">全部360次CSV</a> · <a href="audit/results.jsonl">原始JSONL</a> · <a href="summary.json">聚合统计JSON</a></p></section>'
 controls='''<section><h2>视频审阅</h2><p>预定48段：seed10的全部8条caption×5种时长×16步（40段），再补右手挥动和挥手点头在2/12秒的50/8步对照（8段）。未按成功效果挑选。其余样本全部保留NPY。抽查12秒样例可见挥手包含抬手与放下阶段，并非保证全程持续表达；跌坐起身样例的腾空/落地表现仍需人工审阅。本轮不以完整帧数替代动作成功率。视频相机仅跟随根节点水平位移，字幕显示原世界根X/Z；Y高度与播放时钟不变，原世界轨迹保留在NPY。蓝线是右臂，头部彩色线是朝向轴。</p><label>时长 <select id="duration"><option value="all">全部</option><option>2</option><option>4</option><option>6</option><option>8</option><option>12</option></select></label></section>'''
 appendix='<details><summary>全部360次生成记录与NPY</summary><table><tr><th>ID</th><th>成功</th><th>HTTP耗时/错误</th><th>数据</th></tr>'+''.join(individual)+'</table></details>'
 script='''<script>document.querySelector('#duration').onchange=e=>{for(const c of document.querySelectorAll('article'))c.style.display=e.target.value==='all'||c.dataset.duration===e.target.value?'':'none'}</script></html>'''
 (root/'index.html').write_text(header+intro+speed+note+sources+controls+'<div class="grid">'+''.join(cards)+'</div>'+appendix+script)
 print('DURATION_REPORT_READY',len(rows),len(cards))

if __name__=='__main__':main()
