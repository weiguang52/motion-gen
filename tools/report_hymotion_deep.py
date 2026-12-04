"""Issue7 self-contained numerical/timing report and paired raw-coordinate videos."""
import argparse,html,json,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from serve.benchmark_hymotion import PROMPTS
from serve.hymotion_export import PARENTS

LABELS={'baseline':'FP32 Euler16基线','trim_naive':'直接裁剪（错误位置编号）','trim_preserve':'保留RoPE编号裁剪','strict_compile':'仅严格FP32编译','trim_compile':'保留编号裁剪＋编译','tf32':'TF32','tf32_compile':'TF32＋编译','linear_fp16':'局部FP16（原始）','linear_fp16_compile':'局部FP16＋编译（原始）','linear_fp16_scaled':'局部FP16带缩放','linear_fp16_scaled_compile':'局部FP16带缩放＋编译','gpu_post':'仅GPU后处理/FK','direct':'仅单进程','gpu_compile':'GPU后处理＋严格FP32编译','gpu_trim_compile':'GPU后处理＋裁剪＋严格FP32编译','gpu_direct_compile':'GPU后处理＋编译＋单进程','ab2_10':'AB2 10步','ab2_12':'AB2 12步','euler_12':'Euler 12步对照','cfg_tail3':'Euler16末3步仅条件','cfg_tail4':'Euler16末4步仅条件'}

def render_pair(job):
    baseline,candidate,target=map(Path,job)
    if target.exists():return str(target)
    values=[np.load(p,allow_pickle=True).item() for p in (baseline,candidate)]
    xyz=[v['motion'][0].transpose(2,0,1) for v in values];n=len(xyz[0]);fps=30
    world=[]
    for value in values:
        local=value['local_rot_mats'][0];orient=value['global_orient'][0];allrot=[]
        for j,p in enumerate(PARENTS):allrot.append(orient if p<0 else allrot[p]@local[:,j])
        world.append(allrot[15])
    whole=np.concatenate(xyz);ylow=min(-.1,float(whole[:,:,1].min())-.1);yhigh=max(2.,float(whole[:,:,1].max())+.1)
    bounds=[]
    for axis in (0,2):
        lo,hi=float(whole[:,:,axis].min()),float(whole[:,:,axis].max());mid=(lo+hi)/2
        half=max(.85,(hi-lo)/2+.2,(yhigh-ylow)/2)
        bounds.append((mid-half,mid+half))
    target.parent.mkdir(parents=True,exist_ok=True)
    process=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1200x520','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','21','-pix_fmt','yuv420p',str(target)],stdin=subprocess.PIPE)
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13)
    for t in range(n):
        canvas=Image.new('RGB',(1200,520),'white');draw=ImageDraw.Draw(canvas)
        for v in range(2):
            for side,axis in enumerate((0,2)):
                panel=2*v+side;offset=panel*300;lo,hi=bounds[side]
                scale=min(270/(hi-lo),400/(yhigh-ylow));cx=offset+150;cy=480
                def point(p):return (cx+(float(p[axis])-(lo+hi)/2)*scale,cy-(float(p[1])-ylow)*scale)
                ground=cy-(0-ylow)*scale;draw.line([(offset+10,ground),(offset+290,ground)],fill='#aaaaaa')
                draw.text((offset+8,10),('Baseline Euler16' if v==0 else candidate.parent.name),font=font,fill='black')
                draw.text((offset+8,30),('Front X/Y' if side==0 else 'Side Z/Y'),font=font,fill='black')
                for j,p in enumerate(PARENTS):
                    if p<0:continue
                    draw.line([point(xyz[v][t,p]),point(xyz[v][t,j])],fill=('#2563eb' if j in (14,17,19,21) else '#444444'),width=3)
                for p in xyz[v][t]:
                    x,y=point(p);draw.ellipse((x-2,y-2,x+2,y+2),fill='#666666')
                head=xyz[v][t,15]
                for k,col in enumerate(('#ef4444','#22c55e','#a855f7')):draw.line([point(head),point(head+world[v][t,:,k]*.13)],fill=col,width=2)
                draw.text((offset+8,490),f'{t/fps:.2f}s | blue=right | raw Y-up m',font=font,fill='black')
                draw.line([(offset,0),(offset,520)],fill='#dddddd')
        process.stdin.write(canvas.tobytes())
        if t in (0,n//2,n-1):canvas.save(target.with_name(target.stem+f'_frame{t:04d}.jpg'))
    process.stdin.close()
    if process.wait()!=0:raise RuntimeError('ffmpeg failed')
    return str(target)

def summarize(root):
    result={}
    for directory in root.iterdir():
        if not directory.is_dir() or not (directory/'status.json').exists():continue
        status=json.loads((directory/'status.json').read_text());file=directory/'results.jsonl'
        rows=[json.loads(x) for x in file.read_text().splitlines()] if file.exists() else []
        diffs=[r['difference'] for r in rows if 'difference' in r]
        maxima={k:max((d[k] for d in diffs),default=0.) for k in ('xyz_max_m','xyz_rms_m','rotation_max_deg')}
        passed=len(rows)==55 and status.get('complete') and maxima['xyz_max_m']<=.01 and maxima['xyz_rms_m']<=.002 and maxima['rotation_max_deg']<=1
        durations={}
        for n in (60,120,180,240,360):
            selected=[r for r in rows if r['frames']==n]
            if not selected:continue
            times=[r['http_s'] for r in selected]
            durations[str(n//30)]=dict(n=len(times),mean_s=float(np.mean(times)),p95_s=float(np.percentile(times,95)),effective_fps=n/float(np.mean(times)),inference_s=float(np.mean([r['meta']['inference_s'] for r in selected])),postprocess_s=float(np.mean([r['meta']['postprocess_s'] for r in selected])),export_s=float(np.mean([r['meta']['export_s'] for r in selected])))
        result[directory.name]=dict(status=status,requests=len(rows),gate_pass=bool(passed),differences=maxima,native_bitexact=bool(diffs and all(d['native_rot6d_bitexact'] for d in diffs)),durations=durations)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('--render',action='store_true');a=ap.parse_args();root=a.root.resolve();summary=summarize(root)
    (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    todo=[];cards=[]
    for name,item in summary.items():
        if name=='baseline' or item['requests']!=55:continue
        for act,zh,text in PROMPTS:
            stem=f'{act}_n90_s0';video=root/'videos'/(name+'_'+stem+'.mp4')
            todo.append((root/'baseline'/(stem+'.npy'),root/name/(stem+'.npy'),video))
            cards.append((name,zh,text,video,stem))
        if name in ('gpu_post','gpu_compile','gpu_trim_compile','gpu_direct_compile'):
            for act,zh,text in PROMPTS:
                stem=f'{act}_n360_s0';video=root/'videos'/(name+'_'+stem+'.mp4')
                todo.append((root/'baseline'/(stem+'.npy'),root/name/(stem+'.npy'),video));cards.append((name,zh+'（12秒）',text,video,stem))
    human_cards=[];human_summary={}
    hroot=root/'humanml'
    if (hroot/'caption_sources.json').exists():
        captions=json.loads((hroot/'caption_sources.json').read_text())
        for directory in hroot.iterdir():
            if not directory.is_dir() or not (directory/'status.json').exists() or not (directory/'results.jsonl').exists():continue
            rows=[json.loads(x) for x in (directory/'results.jsonl').read_text().splitlines()]
            maxima={k:max(r['difference'][k] for r in rows) for k in ('xyz_max_m','xyz_rms_m','rotation_max_deg')} if rows else {}
            human_summary[directory.name]=dict(requests=len(rows),differences=maxima,status=json.loads((directory/'status.json').read_text()))
            for caption in captions:
                stem=f"humanml_{caption['id']}_n360_s10";candidate=directory/(stem+'.npy')
                if not candidate.exists():continue
                video=root/'videos'/('humanml_'+directory.name+'_'+stem+'.mp4')
                todo.append((hroot/'baseline'/(stem+'.npy'),candidate,video));human_cards.append((directory.name,caption,video,stem))
    (root/'humanml_summary.json').write_text(json.dumps(human_summary,ensure_ascii=False,indent=2))
    if a.render:
        with ProcessPoolExecutor(max_workers=2) as pool:
            for video in pool.map(render_pair,todo):print('VIDEO',video,flush=True)
    esc=html.escape
    parts=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>HY-Motion issue7 深度提速验证</title><style>body{font:16px system-ui;margin:30px;background:#f5f7fb;color:#172033}table{border-collapse:collapse;background:white;width:100%;margin:15px 0}td,th{padding:9px;border:1px solid #ddd;text-align:left}section{background:white;padding:18px;margin:18px 0;border-radius:10px}video{width:100%;max-width:1200px}small{color:#536078}.pass{color:#157344}.fail{color:#bf3327}select{font-size:17px;padding:8px}code{background:#eee}</style><h1>HY-Motion：第二轮深度提速验证</h1>']
    parts.append('<p>基线 c8f8b2d，FP32 Euler16 / CFG5 / 30fps。全部配置用同一GPU0串行测量，HTTP二进制NPY、响应缓存BYPASS；文本特征缓存开启。每配置55条：5句×2/4/6/8/12秒×2种子，加5句3秒种子0；每时长格n=10。P95仅为经验分位数。有效FPS为返回帧数/整段请求耗时，不代表逐帧流式输出速率。本轮保留原模型能力与原有错误，不宣称改善文本服从或坐地质量。</p><p><b>当前生产8018保持原严格FP32实现，所有新探针默认关闭。数值通过不代表人工质量验收完成；本报告供负责人审阅，确认后才提交推送。</b></p>')
    parts.append('<section><h2>候选建议</h2><p>优先审阅严格FP32的GPU后处理（gpu_post），以及GPU后处理＋编译（gpu_compile）。它们不减少16次网络调用、不改CFG5。裁剪编译、TF32、FP16、低步数或CFG末段方案即使局部有速度收益，也不自动进入生产。多档编译的启动开销和实际热请求速度均单列，不能只报理论省算量。</p></section>')
    parts.append('<section><h2>主要结论</h2><p>Padding keys确实被屏蔽，但联合RoPE使直接裁剪改变文本编号；保留原编号后可恢复近似数值等价，单独裁剪收益有限。长时延主要来自CPU Markley四元数平均，GPU批处理保持相同算法与SG边界语义。TF32与低步数采样器必须同时看角误差，位置接近不等于动作细节保真。</p><p>局部FP16原始路径出现非有限采样/特征分解失败；带输入缩放版本作为单独探针。失败项不做默认启用建议。AB2用于rectified-flow，未套用DPM++的扩散假设。减少CFG分支会改变速度场，也不视为无损优化。</p></section>')
    parts.append('<h2>数值门槛与配置状态</h2><p>门槛：最大坐标分量误差≤1cm、每请求RMS≤2mm、最大局部/根旋转角差≤1°。表中RMS为最差单请求值；bitexact单独列出。完整网格通过才标数值通过。</p><table><tr><th>配置</th><th>请求数</th><th>max XYZ / m</th><th>最差RMS / m</th><th>最大角差 / °</th><th>原生6D逐值一致</th><th>数值门槛</th><th>启动秒</th></tr>')
    for name,item in summary.items():
        d=item['differences'];status=item['status'];q=[format(d[k],'.8g') if item['requests'] else '未测' for k in ('xyz_max_m','xyz_rms_m','rotation_max_deg')];gate='通过；视频待审' if item['gate_pass'] else '未通过 / 未跑完'
        parts.append(f'<tr><td>{esc(LABELS.get(name,name))}<br><small>{esc(name)}</small></td><td>{item["requests"]}/55</td><td>{q[0]}</td><td>{q[1]}</td><td>{q[2]}</td><td>{item["native_bitexact"] if name!="baseline" else "参考"}</td><td class="{"pass" if item["gate_pass"] else "fail"}">{gate}<br>{esc(status.get("error",""))}</td><td>{status.get("startup_wall_s",0):.2f}</td></tr>')
    parts.append('</table><h2>HTTP速度、阶段计时</h2><p>均值 / P95 / 有效FPS；括号为网络采样 / 后处理 / 导出均值。HTTP包括IPC、打包与响应；阶段和不等于HTTP。compile预热和模型加载列入启动时间，不计热请求。原有缓存首包速度不用于本表。</p><table><tr><th>配置</th>'+''.join(f'<th>{s}秒</th>' for s in (2,4,6,8,12))+'</tr>')
    for name,item in summary.items():
        parts.append('<tr><td>'+esc(LABELS.get(name,name))+'</td>')
        for s in (2,4,6,8,12):
            d=item['durations'].get(str(s));parts.append('<td>—</td>' if not d else f'<td>{d["mean_s"]:.4f}s / {d["p95_s"]:.4f}s<br>{d["effective_fps"]:.1f} fps<br><small>({d["inference_s"]:.4f} / {d["postprocess_s"]:.4f} / {d["export_s"]:.4f}) n={d["n"]}</small></td>')
        parts.append('</tr>')
    parts.append('</table><h2>原始证据</h2><p><a href="protocol.json">固定协议</a> · <a href="changes.patch">代码变更补丁</a> · <a href="implementation_manifest.json">代码快照哈希</a> · <a href="verification.json">最终校验</a> · <a href="visual_contact.jpg">5句抽帧对照</a> · <a href="visual_review.json">抽帧审核范围</a> · <a href="summary.json">统计JSON</a> · <a href="post_calibration.json">GPU平滑校准</a> · <a href="baseline_equivalence.json">7条历史基线逐值校验</a> · <a href="regression.log">回归测试</a></p><ul>')
    for name in summary:
        evidence='results.jsonl' if (root/name/'results.jsonl').exists() else 'worker.log'
        parts.append(f'<li>{esc(name)}：<a href="{name}/status.json">配置/状态</a> · <a href="{name}/{evidence}">逐条指标或失败日志</a></li>')
    parts.append('</ul><h2>并列视频审核</h2><p>左侧两视角：基线；右侧两视角：候选。蓝色为右臂，头部RGB为局部轴；同一对使用统一比例和边界，原始导出坐标，不修地面、不对齐动作、不插帧。以是否点头、左右手挥动、真实坐地/保持/站坐转换为人工审查重点。12秒附加样例覆盖长保持。</p><select id="filter"><option value="all">全部配置</option>')
    for name in summary:
        if name!='baseline' and summary[name]['requests']==55:parts.append(f'<option value="{name}">{esc(LABELS.get(name,name))}</option>')
    parts.append('</select>')
    for name,zh,text,video,stem in cards:
        if not video.exists():continue
        rel=video.relative_to(root).as_posix();parts.append(f'<section data-variant="{name}"><h3>{esc(LABELS.get(name,name))}｜{esc(zh)}</h3><p>{esc(text)}</p><video controls preload="none" src="{rel}"></video><p><a href="baseline/{stem}.npy">基线NPY</a> · <a href="{name}/{stem}.npy">候选NPY</a></p></section>')
    parts.append('<h2>HumanML3D原始提示词补测</h2><p>8条原句×5时长×3种子（10/20/30），每配置120条；不改写提示词。数值参考复用issue6冻结的FP32 Euler16原始NPY：上轮已验证工程版137条逐值一致，本轮额外复核7条。此处历史基线只用于数值对比，不拿历史耗时与本轮混算提速率。</p><p><a href="humanml_summary.json">补测统计</a> · <a href="humanml/caption_sources.json">原句、来源及SHA256</a> · <a href="humanml/protocol.json">补测协议</a></p>')
    for name,item in human_summary.items():
        parts.append('<p>'+esc(name)+'：'+str(item['requests'])+'/120；'+esc(json.dumps(item['differences'],ensure_ascii=False))+'；<a href="humanml/'+name+'/results.jsonl">逐条数据</a></p>')
    for name,caption,video,stem in human_cards:
        if not video.exists():continue
        rel=video.relative_to(root).as_posix();parts.append(f'<section data-variant="{name}"><h3>{esc(LABELS.get(name,name))}｜HumanML3D｜{esc(caption["chinese"])}</h3><p>{esc(caption["text"])}</p><video controls preload="none" src="{rel}"></video><p><a href="humanml/baseline/{stem}.npy">历史基线NPY</a> · <a href="humanml/{name}/{stem}.npy">候选NPY</a></p></section>')
    parts.append('<script>document.querySelector("#filter").onchange=e=>document.querySelectorAll("section[data-variant]").forEach(s=>s.hidden=e.target.value!=="all"&&s.dataset.variant!==e.target.value)</script></html>')
    (root/'index.html').write_text(''.join(parts));print('REPORT_COMPLETE',len(summary),'variants',len(cards)+len(human_cards),'video entries',flush=True)
if __name__=='__main__':main()
