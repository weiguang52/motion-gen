"""Issue5 paired native paths: HY16 vs distilled TACD8; no response/text caching."""
import argparse,hashlib,json,time
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from serve.benchmark_hymotion import PROMPTS,characterize
from serve.benchmark_hymotion_durations import SELECTION
from serve.test_dart_daily import stream


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/'results.jsonl').exists():raise RuntimeError('New output directory required')
    backends=[('hy16','http://127.0.0.1:8018',16),('tacd8','http://127.0.0.1:8019',8)]
    prompts=[]
    for source,line,zh in SELECTION:
        path=Path('/home/cxm2/data/HumanML3D/HumanML3D/texts')/(source+'.txt');raw=path.read_bytes()
        prompts.append(dict(id=source,text=raw.decode().splitlines()[line].split('#')[0],chinese=zh,source_sha256=hashlib.sha256(raw).hexdigest(),source_file=str(path),line_number=line+1))
    jobs=[]
    for seed in [10,20,30]:
        for p in prompts:
            for sec in [2,4,6,8,12]:jobs.append(dict(group='humanml',action=p['id'],text=p['text'],chinese=p['chinese'],frames=sec*30,seed=seed))
    for seed in [0,1,2]:
        for key,zh,text in PROMPTS:jobs.append(dict(group='daily',action=key,text=text,chinese=zh,frames=90,seed=seed))
    # Same extra 4-second seated probes as #4: seed0 only.
    for key,zh,text in PROMPTS[3:]:jobs.append(dict(group='daily',action=key,text=text,chinese=zh,frames=120,seed=0))
    cfg=dict(backends=backends,humanml_prompts=prompts,daily_prompts=PROMPTS,humanml_seeds=[10,20,30],daily_seeds=[0,1,2],durations=[2,4,6,8,12],fps=30,cfg=5,expected_requests=len(jobs)*2,response_cache=False,text_cache=False,rewrite=False,duration_estimation=False,postprocessing='official native paths: HY smoothing+mesh floor offset; TACD no smoothing/floor alignment',devices='HY cuda1; TACD cuda0; both RTX4090; paired sequential requests',order='RNG20261204 job permutation; alternate backend first per pair')
    cfg['health']={k:json.load(urlopen(url+'/health')) for k,url,_ in backends}
    (a.out/'frozen_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
    warm=[]
    for key,url,steps in backends:
        for n in [60,360]:
            r,t=stream(url,dict(text=prompts[0]['text'],num_frames=n,sampling_steps=steps,seed=999,continue_from_previous=False))
            warm.append(dict(backend=key,frames=n,timing=t))
    (a.out/'warmups.json').write_text(json.dumps(warm,indent=2))
    rng=np.random.default_rng(20261204)
    with (a.out/'results.jsonl').open('w') as log:
        for ji in rng.permutation(len(jobs)):
            job=jobs[ji];order=backends if ji%2==0 else backends[::-1]
            for key,url,steps in order:
                row=dict(job,backend=key,steps=steps,id=f"{key}_{job['group']}_{job['action']}_n{job['frames']}_s{job['seed']}")
                start=time.perf_counter()
                try:
                    r,t=stream(url,dict(text=job['text'],num_frames=job['frames'],sampling_steps=steps,seed=job['seed'],guidance_scale=5,continue_from_previous=False))
                    assert int(r['lengths'][0])==job['frames'] and r['fps']==30
                    m=characterize(r,job['action']);meta=r['segment_meta'][0]
                    assert m['finite'] and m['orthogonality_error']<1e-4
                    assert meta['model_forward_calls']==steps and not meta['text_cache_hit']
                    assert meta['fk_reference_max_abs_m']<1e-4
                    for name in ['motion','local_rot_mats','global_orient','head_rot_mats','left_wrist_rot_mats','right_wrist_rot_mats','transl','native_rot6d']:assert np.isfinite(r[name]).all()
                    np.save(a.out/(row['id']+'.npy'),r)
                    row.update(success=True,timing=t,meta=meta,metrics=m)
                except Exception as exc:row.update(success=False,error=str(exc),failed_elapsed_s=time.perf_counter()-start)
                log.write(json.dumps(row,ensure_ascii=False)+'\n');log.flush()
                print(row['id'],row['success'],round(row.get('timing',{}).get('total_s',0),3),flush=True)
    print('PAIRED_COMPLETE',len(jobs)*2,flush=True)

if __name__=='__main__':main()
