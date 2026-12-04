"""Exact HumanML3D captions, multiple durations/seeds, real HTTP speed audit."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
from serve.test_dart_daily import stream

SELECTION=[('000009',0,'挥右手'),('000122',1,'左手举过头顶挥动'),('000051',0,'举起双臂拍手'),('000096',0,'左右交替伸展手臂与身体'),('005804',1,'站立挥手并轻微点头'),('000022',0,'向前行走、转身再走回'),('000001',1,'跌坐地面后迅速回到站立'),('000012',2,'向左行走')]


def main():
 p=argparse.ArgumentParser();p.add_argument('--out_dir',type=Path,required=True);p.add_argument('--base_url',default='http://127.0.0.1:8018');p.add_argument('--texts',type=Path,default=Path('/home/cxm2/data/HumanML3D/HumanML3D/texts'));a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
 prompts=[]
 for source,line,zh in SELECTION:
  path=a.texts/(source+'.txt');raw=path.read_bytes();full=raw.decode().splitlines()[line];caption=full.split('#')[0]
  prompts.append(dict(source_id=source,line_number=line+1,source_file=str(path),source_sha256=hashlib.sha256(raw).hexdigest(),caption=caption,chinese=zh,raw_annotation=full))
 config=dict(model='HY-Motion-1.0-Lite',prompts=prompts,durations_s=[2,4,6,8,12],steps=[50,16,8],seeds=[10,20,30],fps=30,cfg=5,num_seeds=1,text_cache=False,rewrite=False,duration_estimation=False,mesh_batch_frames=120,expected_requests=360,sampling='original fixed360-frame flow tensor; only mesh decode frame-batched',order='duration permutation RNG20261204, steps rotated; one request at a time')
 (a.out_dir/'frozen_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
 if (a.out_dir/'results.jsonl').exists():raise RuntimeError('Use a new experiment directory; do not overwrite results')
 warmup,timing=stream(a.base_url,dict(text=prompts[0]['caption'],num_frames=60,sampling_steps=8,seed=999,continue_from_previous=False))
 (a.out_dir/'warmup.json').write_text(json.dumps(dict(timing=timing,meta=warmup['segment_meta']),indent=2))
 rng=np.random.default_rng(20261204)
 with (a.out_dir/'results.jsonl').open('w') as log:
  for seed in config['seeds']:
   for pi,prompt in enumerate(prompts):
    for duration in rng.permutation(config['durations_s']).tolist():
     steps=config['steps'];offset=(seed+pi+duration)%3;order=steps[offset:]+steps[:offset]
     for step in order:
      stem=f"{prompt['source_id']}_d{duration}_steps{step}_s{seed}";started=time.perf_counter()
      row=dict(id=stem,source_id=prompt['source_id'],chinese=prompt['chinese'],caption=prompt['caption'],duration_s=duration,steps=step,seed=seed)
      try:
       r,t=stream(a.base_url,dict(text=prompt['caption'],num_frames=duration*30,sampling_steps=step,seed=seed,continue_from_previous=False))
       n=int(r['lengths'][0]);assert n==duration*30 and r['fps']==30
       for key in ['motion','local_rot_mats','head_rot_mats','left_wrist_rot_mats','right_wrist_rot_mats']:assert np.isfinite(r[key]).all(),key
       meta=r['segment_meta'][0];assert meta['model_forward_calls']==step and not meta['text_cache_hit'] and meta['mesh_batch_frames']==120
       np.save(a.out_dir/(stem+'.npy'),r)
       row.update(success=True,frames=n,actual_duration_s=n/30,timing=t,meta=meta,generated_fps=n/t['total_s'],realtime_multiple=duration/t['total_s'],rtf=t['total_s']/duration)
      except Exception as exc:row.update(success=False,error=type(exc).__name__+': '+str(exc),failed_elapsed_s=time.perf_counter()-started)
      log.write(json.dumps(row,ensure_ascii=False)+'\n');log.flush()
      print(stem,row['success'],round(row.get('timing',{}).get('total_s',row.get('failed_elapsed_s',0)),3),flush=True)
 print('DURATION_AUDIT_COMPLETE',flush=True)

if __name__=='__main__':main()
