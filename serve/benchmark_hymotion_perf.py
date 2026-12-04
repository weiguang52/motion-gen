"""Issue6: fixed captions/seeds, response-cache bypass, aligned endpoint timings."""
import argparse,io,json,time,hashlib
from pathlib import Path
import numpy as np
import requests
from serve.test_dart_daily import stream,metrics
from serve.benchmark_hymotion import PROMPTS,characterize
from serve.benchmark_hymotion_durations import SELECTION
from scipy.spatial.transform import Rotation


def differences(a,b):
    delta=a['motion'].astype(float)-b['motion'].astype(float)
    ra=a['local_rot_mats'][0].astype(float).copy();rb=b['local_rot_mats'][0].astype(float).copy();ra[:,0]=a['global_orient'][0];rb[:,0]=b['global_orient'][0]
    rel=ra@np.swapaxes(rb,-1,-2)
    angles=np.rad2deg(Rotation.from_matrix(rel.reshape(-1,3,3)).magnitude())
    return dict(xyz_max_m=float(np.abs(delta).max()),xyz_rms_m=float(np.sqrt(np.mean(delta**2))),native_rot6d_bitexact=bool(np.array_equal(a['native_rot6d'],b['native_rot6d'])),rotation_max_deg=float(angles.max()),rotation_matrix_max=float(np.abs(ra-rb).max()))


def load_captions(texts):
    prompts=[]
    for source,line,zh in SELECTION:
        path=Path(texts)/(source+'.txt');raw=path.read_bytes()
        prompts.append(dict(id=source,text=raw.decode().splitlines()[line].split('#')[0],chinese=zh,source_file=str(path),source_sha256=hashlib.sha256(raw).hexdigest(),line_number=line+1))
    return prompts


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--label',default='fp32_opt');ap.add_argument('--reference',type=Path);ap.add_argument('--paired',action='store_true');ap.add_argument('--texts',type=Path,default=Path('/home/cxm2/data/HumanML3D/HumanML3D/texts'));a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    assert not (a.out/'results.jsonl').exists(),'Do not overwrite a run'
    cfg={'humanml_prompts':load_captions(a.texts)}
    jobs=[]
    for p in cfg['humanml_prompts']:
        for n in [60,120,180,240,360]:
            for seed in [10,20,30]:jobs.append(dict(group='humanml',action=p['id'],text=p['text'],chinese=p['chinese'],frames=n,seed=seed))
    for act,zh,text in PROMPTS:
        for seed in [0,1,2]:jobs.append(dict(group='daily',action=act,text=text,chinese=zh,frames=90,seed=seed))
    for act,zh,text in PROMPTS[3:]:jobs.append(dict(group='daily',action=act,text=text,chinese=zh,frames=120,seed=0))
    config=dict(source_commit='d48e63b12668df2e0e5250225c6bc69c93edb4c6',jobs=jobs,reference=str(a.reference),label=a.label,paired=a.paired,response_cache=False,steps=16,cfg=5,devices='baseline GPU1; candidate GPU0; RTX4090 each',primary_endpoint='NDJSON /generate_stream: always bypasses response LRU; same as issues4/5',secondary_endpoint='binary NPY /generate use_cache=false; preselected seed10/seed0 subset',caption_sources=cfg['humanml_prompts'])
    (a.out/'frozen_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
    variants=[(a.label,'http://127.0.0.1:8020')]
    if a.paired:variants.insert(0,('baseline','http://127.0.0.1:8018'))
    for label,url in variants:
        stream(url,dict(text='A person stands still.',num_frames=60,seed=999,sampling_steps=16,continue_from_previous=False))
    s=requests.Session();s.trust_env=False;rng=np.random.default_rng(20261204)
    with (a.out/'results.jsonl').open('w') as log:
        for i in rng.permutation(len(jobs)):
            job=jobs[i];stem=f"{job['group']}_{job['action']}_n{job['frames']}_s{job['seed']}"
            order=variants if i%2 else variants[::-1];values={};pending=[]
            for label,url in order:
                row=dict(job,id=label+'_'+stem,stem=stem,variant=label)
                try:
                    result,timing=stream(url,dict(text=job['text'],num_frames=job['frames'],seed=job['seed'],sampling_steps=16,guidance_scale=5,continue_from_previous=False))
                    assert result['motion'].shape==(1,22,3,job['frames'])
                    assert int(result['lengths'][0])==job['frames'] and result['fps']==30
                    for key in ['motion','local_rot_mats','native_rot6d','transl']:assert np.isfinite(result[key]).all()
                    np.save(a.out/(row['id']+'.npy'),result)
                    row.update(success=True,timing=timing,meta=result['segment_meta'][0],metrics=characterize(result,job['action']));values[label]=result
                    if (job['group']=='humanml' and job['seed']==10 and job['frames'] in [60,120,360]) or (job['group']=='daily' and job['seed']==0):
                        start=time.perf_counter();r=s.post(url+'/generate',json=dict(text=job['text'],num_frames=job['frames'],seed=job['seed'],sampling_steps=16,guidance_scale=5,use_cache=False),timeout=120);elapsed=time.perf_counter()-start;r.raise_for_status();assert r.headers['X-Motion-Cache']=='BYPASS'
                        other=np.load(io.BytesIO(r.content),allow_pickle=True).item();np.testing.assert_array_equal(other['motion'],result['motion'])
                        row['npy_http_s']=elapsed
                except Exception as e:row.update(success=False,error=type(e).__name__+': '+str(e))
                pending.append(row)
            for row in pending:
                if row['success'] and row['variant']!='baseline':
                    ref=values.get('baseline')
                    if ref is None:ref=np.load(a.reference/('baseline_'+stem+'.npy'),allow_pickle=True).item()
                    row['difference']=differences(ref,values[row['variant']])
                log.write(json.dumps(row,ensure_ascii=False)+'\n');log.flush()
                print(row['id'],row['success'],round(row.get('timing',{}).get('total_s',0),3),flush=True)
    print('PERF_COMPLETE',a.label,flush=True)

if __name__=='__main__':main()
