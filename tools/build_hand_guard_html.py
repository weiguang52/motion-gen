"""Readable audit index with fixed-seed videos and all paired outcomes."""
import argparse,html,json
from pathlib import Path


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root;summary=json.loads((root/'summary.json').read_text());esc=lambda x:html.escape(str(x));tables=[];paired=[];videos=[];extras=[]
 for folder,s in summary.items():
  off,on=s['arms']['0'],s['arms']['1'];table=[]
  for prompt,d in s['by_prompt'].items():table.append(f"<tr><td>{prompt}</td><td>{d['arms']['0']['success']}/20</td><td>{d['arms']['1']['success']}/20</td></tr>")
  tables.append(f'''<section><h2>{folder}</h2><p>关闭 {off['success']}/80 → 开启 {on['success']}/80；差值 {s['delta_pp']:.2f}个百分点；改善/退化 {s['wins']}/{s['losses']}。McNemar p={s['mcnemar_exact_p']:.4f}，按种子成组置换 p={s['seed_cluster_permutation_p']:.4f}；种子簇bootstrap差值95%区间 {s['seed_cluster_bootstrap_delta95_pp'][0]:.2f}–{s['seed_cluster_bootstrap_delta95_pp'][1]:.2f}个百分点。</p><table><tr><th>动作</th><th>关闭</th><th>开启</th></tr>{''.join(table)}</table><p>首包平均/P95：关闭 {off['first_s']['mean']:.3f}/{off['first_s']['p95']:.3f}s，开启 {on['first_s']['mean']:.3f}/{on['first_s']['p95']:.3f}s。整段平均/P95：关闭 {off['total_s']['mean']:.3f}/{off['total_s']['p95']:.3f}s，开启 {on['total_s']['mean']:.3f}/{on['total_s']['p95']:.3f}s。额外候选 {on['total_retries']}；兜底块 {on['fallback_chunks']}/{on['chunks']}。</p><p>预设≥10个百分点且p&lt;0.05参考门槛：<b>{'通过' if s['reference_gate_pass'] else '未通过'}</b>。<a href="{folder}/frozen_config.json">冻结配置</a> · <a href="{folder}/results.jsonl">全部逐次记录</a></p></section>''')
  rows=[json.loads(line) for line in (root/folder/'results.jsonl').read_text().splitlines()];pairs={}
  for r in rows:pairs.setdefault((r['seed'],r['prompt_id']),{})[r['guard']]=r
  for (seed,prompt),pair in pairs.items():
   o,n=pair[False],pair[True];mark='改善' if n['score']['success'] and not o['score']['success'] else ('退化' if o['score']['success'] and not n['score']['success'] else '相同')
   paired.append(f"<tr><td>{folder}</td><td>{seed}</td><td>{esc(o['chinese'])}</td><td>{o['score']['success']}</td><td>{n['score']['success']}</td><td>{mark}</td><td>{n['total_retries']}</td><td><a href='{folder}/{o['id']}.npy'>关闭NPY</a> / <a href='{folder}/{n['id']}.npy'>开启NPY</a></td></tr>")
  if folder.startswith('block_'):
   for r in rows:
    if r['seed'] not in (20,21):continue
    videos.append(f'''<article><h3>{esc(r['chinese'])} · {folder} · seed {r['seed']} · guard {int(r['guard'])}</h3><p>{esc(r['text'])}</p><video controls preload="none" src="{folder}/{r['id']}.mp4"></video><p>独立整段几何判定：{r['score']['success']}；重采{r['total_retries']}，兜底块{r['fallback_chunks']}；总耗时{r['timing']['total_s']:.3f}s。此判定不覆盖挥手节奏或自然度。</p></article>''')
 for variant in ['babel','humanml3d']:
  folder='extras_'+variant;rows=json.loads((root/folder/'results.json').read_text());cfg=[];state=[]
  for scale in [5,7.5]:
   group=[r for r in rows if r.get('cfg')==scale];cfg.append(f"CFG {scale}: {sum(r['score']['success'] for r in group)}/3")
  for r in rows:
   if r['type']!='state_prefix':continue
   m=r['wave_metrics'];state.append(f"<tr><td>{r['seed']}</td><td>{r['explicit']}</td><td>{r['anchor_pelvis_m']:.2f}</td><td>{m['pelvis_height_min']:.2f}–{m['pelvis_height_max']:.2f}</td><td>{r['score']['success']}</td></tr>")
   if r['seed']==50:videos.append(f'''<article><h3>坐姿前缀探针 · {variant} · 明确状态={r['explicit']}</h3><p>先坐地8秒，再表达3秒：{esc(r['text'])}</p><video controls preload="none" src="{folder}/{r['id']}.mp4"></video><a href="{folder}/{r['id']}.npy">NPY</a></article>''')
  extras.append(f"<section><h2>{variant}：探索性补充</h2><p>{'；'.join(cfg)}，仅3种子，未显示提高CFG的命中收益，不能据此断言一般无效。</p><table><tr><th>seed</th><th>明确坐地前缀</th><th>前缀末骨盆m</th><th>表达阶段骨盆范围m</th><th>手部几何命中</th></tr>{''.join(state)}</table><p>前缀本身未必是正确地坐；高度仅是诊断，不是坐地成功指标。</p></section>")
 header='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>DART #3 左右手校验测试</title><style>body{font:16px/1.6 system-ui;max-width:1450px;margin:30px auto;padding:0 20px;background:#f4f6fa;color:#172033}section,article{background:white;border-radius:12px;padding:18px;margin:14px 0}h1,h2{color:#173d68}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #d2d9e2;padding:7px}video{width:100%;background:#fff}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:12px}a{color:#075abb}.warning{border-left:5px solid #d97706}code{overflow-wrap:anywhere}details{margin:20px 0}pre{white-space:pre-wrap}</style><h1>DART 左右手几何校验与有限重采</h1><p>2026-12-04 · motion-gen issue #3，关联 #2 · 模型/骨架测试，不含IK与真机。</p>'''
 conclusion='''<section class="warning"><h2>结论：实现完成，尚不能保证左右手正确</h2><p>实现了单侧关键词、相对躯干几何检查、有限换种子重采、最优失败回退、JSON/NPY日志及可选候选块。只有选中候选才更新会话历史/根变换；关闭、双侧或无侧文本不增加模型采样。26项测试通过，关闭路径与之前真实模型输出逐位一致。</p><p>两轮正式测试合计640次：第一轮逐8帧，第二轮最长32帧候选块。第二轮HumanML3D从62/80到69/80，改善7个、退化0个，p=0.0156；其中挥左手仅从2/20到9/20，仍有11/20未通过。BABEL仅61/80到62/80。所有组均未达到预设至少10个百分点的参考提升门槛，因此保持默认关闭，不宣布问题彻底解决。</p><p>较长观察窗口有真实延迟成本：HumanML3D首包平均0.143→0.680秒，P95约1.664秒；整段平均0.893→1.237秒，P95约3.272秒。不能宣称重采代价极低或所有请求都实时。BABEL举左臂多为几何幅度/单侧性失败，不是所有失败都能由重采反转检测修好。</p></section>'''
 methods='''<section><h2>测试口径与范围</h2><p>每轮：两套官方预训练权重，左右挥手/左右举臂4种文本，20种子，各3秒，开关成对，交替执行顺序；CFG5、10步DDPM、FP32、每次reset。第一轮种子0–19；窗口扩展后使用独立种子20–39。跨轮种子不同，不能仅凭两轮差值断言窗口变化的因果效应；主要结论来自各轮内部成对比较。</p><p>整段独立几何口径：挥手要求指定腕相对同侧肩路程≥0.20m，举臂要求相对Y跨度≥0.15m；两者均要求路程≥另一侧1.25倍，最高相对Y至少高出另一侧0.05m。这个口径不使用内部guard分数，但仍只是几何代理，不是人工语义/自然度评分。全部样本均保留，未把内部通过率当动作成功率。</p><p>重采最多3次额外候选（4次总候选）。模糊情况不强行改动作；全失败则选优势最大候选并标fallback。候选块不跨文本变化，最多4个primitive；只有完成一个候选块后才输出，对长请求仍是增量生成。原8帧与32帧的包间隔不宜直接当同等块大小对比。</p><p>人体资产/坐标约定沿用#2兼容配置，未重新训练模型，未改变原始数据。无法由概率性失败直接认定训练集镜像增强就是原因。</p><p><a href="summary.json">完整统计JSON</a> · <a href="unit_block.log">26项测试日志</a> · <a href="compatibility_checks.json">真实关闭/双侧跳过一致性</a> · <a href="client.log">32帧块客户端保存检查</a></p></section>'''
 supplemental='''<section><h2>坐姿文本与CFG补充结果</h2><p>BABEL明确携带坐地前缀后，部分骨盆高度漂移减少，但手部表达仍不正确；HumanML3D未稳定改善，且其坐下前缀本身常未形成明确地坐。不能把“姿态更低”当作“坐地表达成功”。CFG从5升到7.5的3种子小样本没有显示命中收益。</p></section>'''
 appendix='<details><summary>全部320组成对记录（640次正式生成）</summary><table><tr><th>轮次/模型</th><th>seed</th><th>动作</th><th>关闭</th><th>开启</th><th>变化</th><th>额外候选</th><th>原始数据</th></tr>'+''.join(paired)+'</table></details>'
 footer='''<section><h2>使用与后续</h2><p>新增可选参数：hand_guard、hand_guard_retries、hand_guard_block_primitives、seed、guidance_scale；对应环境变量与限制见docs/DART_BACKEND.md。meta包含触发、候选种子、选中候选、重试数和fallback，客户端在segment_meta完整保留。旧DiT/AR-DiT路径未启用这些逻辑。</p><p>下一步应针对“明确反转”“动作不足”“双侧动作”“姿态保持”分别评估，而不是继续提高重采次数。默认不开启guard；若试用，建议显式指定参数并保留fallback日志。完整解决仍需更强条件约束或模型层面的单侧表达能力，当前issue保持开放。</p><p>下方视频固定使用第二轮seed20/21（四类动作、开关均展示），另含seed50的坐姿前缀探针。其他种子全部保留NPY和逐次记录，没有挑选成功样例替代总体结果。</p></section>'''
 (root/'index.html').write_text(header+conclusion+methods+''.join(tables)+supplemental+''.join(extras)+footer+'<div class="grid">'+''.join(videos)+'</div>'+appendix+'</html>')
 print('HTML_READY',root/'index.html',len(videos),'videos')

if __name__=='__main__':main()
