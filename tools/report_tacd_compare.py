import argparse,csv,html,json
from pathlib import Path
import numpy as np


def selected(r):
    return r['success'] and (r['group']=='daily' or (r['seed']==10 and r['frames'] in (60,180,360)))


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    rows=[json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
    good=[r for r in rows if r['success']];summary=[]
    for group,ns in [('humanml',[60,120,180,240,360]),('daily',[90,120])]:
        for n in ns:
            for backend in ['hy16','tacd8']:
                vals=[r for r in good if r['group']==group and r['frames']==n and r['backend']==backend]
                if not vals:continue
                t=np.array([r['timing']['total_s'] for r in vals])
                summary.append(dict(group=group,backend=backend,seconds=n/30,n=len(vals),http_mean_s=float(t.mean()),http_p50_s=float(np.median(t)),http_p95_s=float(np.percentile(t,95)),generated_fps=float(n*len(vals)/t.sum()),realtime_multiple=float(n/30*len(vals)/t.sum()),aits_mean_s=float(np.mean([r['meta']['aits_model_s'] for r in vals]))))
    (root/'summary.json').write_text(json.dumps(summary,indent=2))
    with (root/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','backend','group','text','chinese','frames','seed','success','http_s'])
        for r in rows:w.writerow([r[k] for k in ['id','backend','group','text','chinese','frames','seed','success']]+[r.get('timing',{}).get('total_s')])
    esc=lambda x:html.escape(str(x));table=[];cards=[];diagnostics=[]
    for s in summary:
        table.append('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in [s['group'],s['seconds'],s['backend'],s['n'],f"{s['http_mean_s']:.3f}",f"{s['http_p50_s']:.3f}",f"{s['http_p95_s']:.3f}",f"{s['generated_fps']:.1f}",f"{s['realtime_multiple']:.2f}"])+'</tr>')
    for r in rows:
        ident=esc(r['id'])
        if not r['success']:cards.append('<article>'+ident+' '+esc(r.get('error'))+'</article>');continue
        m=r['metrics'];side=m.get('side_geometry',{}).get('success','不适用')
        video=f'<video controls preload="none" src="{ident}.mp4"></video>' if selected(r) else '<p>未选视频，完整NPY可下载。</p>'
        cards.append(f'''<article data-group="{r['group']}" data-backend="{r['backend']}"><h3>{esc(r['chinese'])} · {r['backend']} · {r['frames']/30:g}s · seed{r['seed']}</h3><p>{esc(r['text'])}</p>{video}<p>HTTP {r['timing']['total_s']:.3f}s；AITS {r['meta']['aits_model_s']:.3f}s；颈头X跨度 {m['neck_head_xyz_range_deg'][0]:.1f}°；指定侧几何 {side}</p><p>骨盆起/末 {m['pelvis_start_m']:.3f}/{m['pelvis_end_m']:.3f}m；脚最低Y {m['foot_min_y_m']:.3f}m。仅诊断，非接触验收。</p><a href="{ident}.npy">NPY</a></article>''')
        if r['group']=='daily':diagnostics.append(dict(id=r['id'],backend=r['backend'],action=r['action'],frames=r['frames'],seed=r['seed'],metrics=m))
    (root/'quality_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    header='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>TACD8 vs HY16</title><style>body{font:16px/1.65 system-ui;max-width:1450px;margin:30px auto;padding:0 20px;background:#f3f6fa;color:#172334}section,article{background:white;padding:18px;margin:12px 0;border-radius:10px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd5e0;padding:8px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:12px}video{width:100%}select{padding:8px}</style><h1>TACD 8步蒸馏 vs HY-Motion-Lite 16步</h1><p>2026-12-04 · motion-gen issue #5</p><section><h2>实验口径</h2><p>8条HumanML原句×5时长×3种子×2模型=240次；5条日常原句×3秒×3种子×2模型=30次；两个坐姿动作4秒seed0×2模型=4次，共274次。单样本、缓存/改写/时长预测关闭。HTTP包含编码、生成、解码、FK检查、JSON及接收，不含模型初始化和渲染。</p><p>HY在GPU1、TACD在GPU0，均RTX4090；逐对交替先后，固定随机顺序，不并发生成。TACD为BF16蒸馏权重+Qwen3-0.6B，HY为原权重+Qwen3-8B；不是仅采样步数的消融。</p><p>HY核心固定360帧并用原生平滑/网格地面对齐；TACD按请求长度采样，直接22关节FK，无平滑/地面对齐。不将速度全归因于蒸馏。原生XYZ已含根平移，独立FK检查后直接导出，未重复相加。没有调用52关节网格解码。</p><p>仍整段生成，不支持prefix/动态texts。播放固定30fps，相机仅水平跟随并显示原根位移。几何/高度诊断不等同于自然度、接触或完整语义验收。</p></section>'''
    notes=root/'review_notes.html'
    if notes.exists():header=header.replace('<section><h2>实验口径</h2>',notes.read_text()+'<section><h2>实验口径</h2>',1)
    info=f'<section><p>成功{len(good)}/{len(rows)}，失败完整保留。预定视频：全部日常样本及HumanML seed10的2/6/12秒两版本，共82段；未按效果挑选。其余原始NPY保留。</p>'
    links=' · '.join(f'<a href="{f}">{f}</a>' for f in ['frozen_config.json','results.jsonl','results.csv','summary.json','quality_diagnostics.json','verification.json'])
    speed='<section><h2>实际生成（缓存关闭）</h2><table><tr><th>集合</th><th>秒</th><th>模型</th><th>n</th><th>均值s</th><th>P50s</th><th>P95s</th><th>生成fps</th><th>实时倍率</th></tr>'+''.join(table)+'</table></section>'
    controls='<section><select id="group"><option value="all">全部集合</option><option value="daily">日常5句</option><option value="humanml">HumanML</option></select><select id="backend"><option value="all">全部模型</option><option value="hy16">HY16</option><option value="tacd8">TACD8</option></select></section>'
    footer='''<script>function filter(){let g=document.querySelector('#group').value,b=document.querySelector('#backend').value;for(let a of document.querySelectorAll('article'))a.style.display=(g==='all'||a.dataset.group===g)&&(b==='all'||a.dataset.backend===b)?'':'none'}document.querySelector('#group').onchange=filter;document.querySelector('#backend').onchange=filter;</script></html>'''
    (root/'index.html').write_text(header+info+links+'</section>'+speed+controls+'<div class="grid">'+''.join(cards)+'</div>'+footer)
    print('REPORT_READY',len(rows),sum(selected(r) for r in rows))

if __name__=='__main__':main()
