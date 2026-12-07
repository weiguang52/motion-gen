import json,re,shutil,hashlib,statistics
from pathlib import Path
p=Path(__file__).resolve().parent;q=Path('reviews/issue9-standard-vs-lite');q.mkdir(parents=True,exist_ok=True)
s=json.loads((p/'summary.json').read_text());mem=[]
for k,v in s.items():mem.append({'profile':k,'path':'preencoded generation','allocated_GiB':max(r['peak_allocated_GiB'] for r in v['table'].values()),'reserved_GiB':max(r['peak_reserved_GiB'] for r in v['table'].values())})
online=[]
for k in ('lite','standard'):
 d=json.loads((p/('online_'+k+'.json')).read_text());rs=d['requests'];assert d['success'] and len(rs)==16 and not any(r['meta']['text_cache_hit'] for r in rs)
 mem.append({'profile':k+'_c0','path':'full resident direct Runtime','allocated_GiB':d['peak_allocated']/2**30,'reserved_GiB':d['peak_reserved']/2**30})
 online.append({'variant':k,'n_warm':8,'first_encode_s':rs[0]['meta']['text_encode_s'],'warm_uncached_encode_mean_s':statistics.mean(r['meta']['text_encode_s'] for r in rs[8:]),'path':'full resident Runtime, not HTTP; core8 repeated twice; cache disabled; compile0'})
(p/'memory_summary.json').write_text(json.dumps(mem,indent=2));(p/'online_text_summary.json').write_text(json.dumps(online,indent=2))
extra='<h2>远程评审补充</h2><p>新增真实全常驻、文本缓存关闭的两版编码测量；原矩阵HTTP仍为预编码路径。显存为Torch allocator峰值，不含其他进程和CUDA上下文。</p><p><a href="memory_summary.json">显存表</a> | <a href="online_text_summary.json">在线编码汇总</a> | <a href="quality_summary.csv">动作诊断汇总</a> | <a href="quality_per_clip.jsonl">逐动作诊断</a> | <a href="diagnostic_protocol.md">代理指标定义与局限</a></p><p>头/胸旋转跨度、手腕运动占优、低骨盆与顺序代理不等于语义成功率；人工评分待完成。</p>'
shtml=(p/'index.html').read_text();shtml=shtml.replace('</body>',extra+'</body>');(p/'index.html').write_text(shtml)
files=set(['index.html','blind.html','verification.json','changes.patch','source_manifest.json','tests.log','summary.json','timing.csv','compile_checks.json','geometry_diagnostics.json','unblind_key.json','protocol.json','caption_sources.json','text_features.json','startup_peak_checks.json','resident_probe.json','online_lite.json','online_standard.json','memory_summary.json','online_text_summary.json','quality_summary.csv','quality_summary.json','quality_per_clip.jsonl','diagnostic_protocol.md','summarize_review.py','online_probe.py','package_review.py'])
for page in ('index.html','blind.html'):
 for link in re.findall(r'(?:href|src)="([^"#]+)"',(p/page).read_text()):
  if '://' not in link:files.add(link)
files.update(str(x.relative_to(p)) for x in (p/'videos').glob('*.mp4'))
for label in s:files.add(label+'/results.jsonl');files.add(label+'/status.json')
# Redact host-specific absolute paths in published text. Original evidence remains untouched.
for f in sorted(files):
 src=p/f;assert src.is_file(),f;dest=q/f;dest.parent.mkdir(parents=True,exist_ok=True)
 if src.suffix=='.mp4':shutil.copyfile(src,dest);continue
 text=src.read_text();text=text.replace('<EXPERIMENT>','<EXPERIMENT>').replace('<DATA_ROOT>','<DATA_ROOT>')
 assert not re.search(r'(?:hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})',text),f
 dest.write_text(text)
(q/'README.md').write_text('''# Issue #9 remote review package

Download this branch as ZIP, extract it, then open index.html locally. Open blind.html first for anonymous review; unblind_key.json and the main report reveal model labels. GitHub raw HTML does not execute as a webpage. All 88 MP4s are included (about 19 MiB). No weights, datasets or NPY motion assets are included.

Published JSON/log/patch paths are redacted as <DATA_ROOT>/<EXPERIMENT>; source_manifest hashes refer to original source files, not redacted publication. Original evidence is retained remotely. The patch is for code review, not deployment; no experiment implementation is merged. Quality proxies are exploratory and NOT manual success labels. See diagnostic_protocol.md. The benchmark has three generation seeds but no repeated machine/session runs. Online encoder measurements are direct Runtime calls, not full HTTP end-to-end.
''')
manifest={str(x.relative_to(q)):hashlib.sha256(x.read_bytes()).hexdigest() for x in q.rglob('*') if x.is_file() and x.name!='package_manifest.json'};(q/'package_manifest.json').write_text(json.dumps(manifest,indent=2));print('PACKAGE',len(manifest),'MiB',sum(x.stat().st_size for x in q.rglob('*') if x.is_file())/2**20)
