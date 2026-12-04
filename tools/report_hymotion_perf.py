import argparse,csv,html,json
from pathlib import Path
import numpy as np
from serve.benchmark_hymotion_perf import differences


def selected(row):
    return (row['group']=='daily' and row['frames']==90 and row['seed']==0) or (row['group']=='humanml' and row['frames']==360 and row['seed']==10)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);a=ap.parse_args();root=a.root
    rows=[]
    for profile in ['fp32','bf16','compile_fp32','fp32_rope','compile_cuda']:
        f=root/profile/'results.jsonl'
        if f.exists():
            for line in f.read_text().splitlines():
                r=json.loads(line);r['folder']=profile;rows.append(r)
    good=[r for r in rows if r['success']];variants=list(dict.fromkeys(r['variant'] for r in rows));stats=[];numeric=[]
    for variant in variants:
        values=[r for r in good if r['variant']==variant]
        for n in [60,90,120,180,240,360]:
            group=[r for r in values if r['frames']==n and r['group']==('daily' if n==90 else 'humanml')]
            if not group:continue
            t=np.array([r['timing']['total_s'] for r in group]);binary=[r['npy_http_s'] for r in group if 'npy_http_s' in r]
            stats.append(dict(variant=variant,seconds=n/30,n=len(group),mean_s=float(t.mean()),p50_s=float(np.median(t)),p95_s=float(np.percentile(t,95)),fps=float(n*len(group)/t.sum()),text_hits=sum(r['meta']['text_cache_hit'] for r in group),npy_n=len(binary),npy_mean_s=float(np.mean(binary)) if binary else None,npy_p95_s=float(np.percentile(binary,95)) if binary else None))
        if variant=='baseline':continue
        errors=[]
        for r in values:
            ref=np.load(root/'fp32'/('baseline_'+r['stem']+'.npy'),allow_pickle=True).item()
            actual=np.load(root/r['folder']/(r['id']+'.npy'),allow_pickle=True).item()
            d=differences(ref,actual);d['id']=r['id'];d['frames']=r['frames'];errors.append(d)
        xyz=max((d['xyz_max_m'] for d in errors),default=float('inf'))
        rms=float(np.sqrt(sum(d['xyz_rms_m']**2*d['frames'] for d in errors)/sum(d['frames'] for d in errors))) if errors else float('inf')
        rotation=max((d['rotation_max_deg'] for d in errors),default=float('inf'));exact=sum(d['native_rot6d_bitexact'] for d in errors)
        gate=(xyz<=1e-5 and rms<=1e-6 and exact==len(errors)) if variant in ('fp32_opt','fp32_rope') else (xyz<=.01 and rms<=.002 and rotation<=1)
        numeric.append(dict(variant=variant,n=len(errors),xyz_max_m=xyz,xyz_rms_m=rms,rotation_max_deg=rotation,native_rot6d_bitexact_count=exact,passes_numeric_gate=gate,all_differences=errors))
    (root/'summary.json').write_text(json.dumps(stats,indent=2));(root/'numeric_summary.json').write_text(json.dumps(numeric,indent=2))
    with (root/'results.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['id','variant','text','frames','seed','success','http_json_s','http_npy_s','text_cache_hit'])
        for r in rows:w.writerow([r['id'],r['variant'],r['text'],r['frames'],r['seed'],r['success'],r.get('timing',{}).get('total_s'),r.get('npy_http_s'),r.get('meta',{}).get('text_cache_hit')])
    order={'baseline':0,'fp32_opt':1,'fp32_rope':2,'compile_fp32':3,'compile_cuda':4,'bf16':5}
    rows.sort(key=lambda r:(r['group']!='daily',r['action'],r['frames'],r['seed'],order[r['variant']]))
    stats.sort(key=lambda r:(r['seconds'],order[r['variant']]))
    esc=lambda x:html.escape(str(x));table=[];nums=[];cards=[]
    for s in stats:
        table.append('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in [s['variant'],s['seconds'],s['n'],f"{s['mean_s']:.3f}",f"{s['p95_s']:.3f}",f"{s['fps']:.1f}",s['text_hits'],s['npy_n'],f"{s['npy_mean_s']:.3f}" if s['npy_mean_s'] else '-'])+'</tr>')
    for d in numeric:
        nums.append('<tr>'+''.join('<td>'+esc(x)+'</td>' for x in [d['variant'],d['n'],f"{d['xyz_max_m']:.8f}",f"{d['xyz_rms_m']:.8f}",f"{d['rotation_max_deg']:.5f}",d['native_rot6d_bitexact_count'],d['passes_numeric_gate']])+'</tr>')
    for r in rows:
        path=r['folder']+'/'+r['id'];video=f'<video controls preload="none" src="{path}.mp4"></video>' if selected(r) and (root/(path+'.mp4')).exists() else ''
        cards.append(f'''<article data-v="{r['variant']}" data-g="{r['group']}" data-video="{int(bool(video))}"><h3>{esc(r['chinese'])} · {r['variant']} · {r['frames']/30:g}s · seed{r['seed']}</h3><p>{esc(r['text'])}</p>{video}<p>成功={r['success']}；HTTP {r.get('timing',{}).get('total_s',0):.3f}s；文本特征命中={r.get('meta',{}).get('text_cache_hit')}</p><a href="{path}.npy">原始NPY</a></article>''')
    header='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>HY16 issue6 工程提速</title><style>body{font:16px/1.65 system-ui;max-width:1500px;margin:30px auto;padding:0 20px;background:#f3f6fa;color:#182638}section,article{background:#fff;padding:18px;margin:15px 0;border-radius:10px}table{border-collapse:collapse;width:100%}td,th{padding:8px;border:1px solid #ccd5e0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:10px}video{width:100%}pre{white-space:pre-wrap}select{padding:8px}</style><h1>HY-Motion-Lite 16步：工程提速与数值对照</h1><section><h2>口径与边界</h2><p>保持同一权重、16步、CFG5、30fps和原始13句。HumanML8句×5时长×3种子=120，原5日常句×3种子=15，补4秒坐姿2例，每版本137条。FP32优化与冻结d48基线逐对顺序生成；BF16/compile候选随后运行并复用同配置参考。GPU0/GPU1均4090，不并发采样。</p><p>主表是NDJSON整段接收，与#4/#5一致，stream始终绕过响应LRU；附表为预定seed子集的二进制NPY完整接收，显式use_cache=false，不能混算。文本特征缓存是被测优化，命中/未命中逐条记录；不将动作缓存命中当生成速度。初始化/编译成本另计。</p><p>轻量解码仍计算原52骨架及全部24256顶点Y蒙皮，以全片网格最低Y统一接地，不用关节高度替代、不改变平滑。重复Mesh FK核验移至真实固定骨架启动自检；二进制IPC不使用pickle、带长度和容量校验。BF16和compile是独立数值候选，不预设无损或默认启用。</p></section>'''
    notes=(root/'review_notes.html').read_text() if (root/'review_notes.html').exists() else ''
    links='<section>'+' · '.join(f'<a href="{p}">{p}</a>' for p in ['summary.json','numeric_summary.json','results.csv','candidate_status.json','rope_status.json','process_startup.json','verification.json','unit.log','prewarm_acceptance.json','video_reuse.json','implementation_manifest.json'])+'</section>'
    speed='<section><h2>真实生成速度：均值/P95/FPS</h2><table><tr><th>版本</th><th>秒</th><th>n</th><th>JSON均值s</th><th>P95s</th><th>生成fps</th><th>文本命中n</th><th>NPY子集n</th><th>NPY均值s</th></tr>'+''.join(table)+'</table></section>'
    numbers='<section><h2>相同提示词/种子/时长的数值偏差</h2><table><tr><th>版本</th><th>样本n</th><th>XYZ最大m</th><th>XYZ加权RMS m</th><th>含根旋转最大角差°</th><th>原生6D逐位相同n</th><th>预设数值门槛通过</th></tr>'+''.join(nums)+'</table><p>FP32工程门槛：最大1e-5m、RMS1e-6m、旋转逐位一致；BF16/compile候选：最大1cm、RMS2mm、角差1°。数值通过也不冒称完整自然度人工验收。</p></section>'
    controls='<section><select id="variant"><option value="all">全部版本</option>'+''.join(f'<option>{v}</option>' for v in variants)+'</select><select id="view"><option value="videos">只看预定视频</option><option value="all">全部原始样本</option></select><select id="group"><option value="all">全部类别</option><option value="daily">日常5句</option><option value="humanml">HumanML3D</option></select><p>预定视频：各版本日常5句seed0及HumanML8句12秒seed10。严格相同的FP32数据可复用已核验同数据视频，不把复用称为新采样。</p></section>'
    footer="""<script>function filter(){let v=document.querySelector('#variant').value,g=document.querySelector('#group').value,w=document.querySelector('#view').value;for(let a of document.querySelectorAll('article'))a.style.display=(v==='all'||a.dataset.v===v)&&(g==='all'||a.dataset.g===g)&&(w==='all'||a.dataset.video==='1')?'':'none'}for(let s of document.querySelectorAll('select'))s.onchange=filter;filter()</script></html>"""
    (root/'index.html').write_text(header+notes+links+speed+numbers+controls+'<div class="grid">'+''.join(cards)+'</div>'+footer)
    print('PERF_REPORT_READY',len(rows),len(stats))

if __name__=='__main__':main()
