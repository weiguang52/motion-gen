"""Resident-model 50/16/8-step audit, no prompt rewriting or duration prediction."""
import argparse,json,time
from pathlib import Path
from urllib.request import urlopen
import numpy as np
from scipy.spatial.transform import Rotation
from serve.test_dart_daily import stream,metrics
from serve.benchmark_hand_guard import whole_clip_score

PROMPTS=[('nod','站立反复点头','A person stands still and nods their head repeatedly.'),('wave_right','站立挥右手','A person stands still and waves their right hand.'),('wave_left','站立挥左手','A person stands still and waves their left hand.'),('sit','从站立坐到地上','A person transitions from standing to sitting on the floor.'),('seated_wave','坐在地上挥右手','A person sits on the floor and waves their right hand.')]


def characterize(r,key):
    result=metrics(r);local=r['local_rot_mats'][0];angles=Rotation.from_matrix(local[:,12]@local[:,15]).as_euler('XYZ',degrees=True)
    result['neck_head_xyz_range_deg']=np.ptp(angles,axis=0).tolist()
    xyz=r['motion'][0].transpose(2,0,1)
    result['pelvis_start_m']=float(xyz[0,0,1]);result['pelvis_end_m']=float(xyz[-1,0,1]);result['foot_min_y_m']=float(xyz[:,[10,11],1].min())
    if key in ['wave_right','wave_left','seated_wave']:result['side_geometry']=whole_clip_score(r,'left' if key=='wave_left' else 'right','wave')
    return result


def main():
 p=argparse.ArgumentParser();p.add_argument('--base_url',default='http://127.0.0.1:8018');p.add_argument('--out_dir',type=Path,required=True);a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
 config=dict(model='HY-Motion-1.0-Lite',steps=[50,16,8],seeds=[0,1,2],fps=30,primary_frames=90,sit_extension_frames=120,cfg=5,num_seeds=1,disable_rewrite=True,disable_duration_est=True,text_cache=False,postprocessing='unchanged upstream',prompts=PROMPTS,sequence_sampling='upstream fixed360-frame tensor and valid-length mask; no speed-altering length hack',steps_note='same native checkpoint, ordinary reduced Euler steps; not distilled weights')
 with urlopen(a.base_url+'/health') as resp:config['service_health']=json.load(resp)
 (a.out_dir/'frozen_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
 warmups=[]
 for key,zh,text in PROMPTS:
  r,t=stream(a.base_url,dict(text=text,num_frames=90,sampling_steps=8,seed=999,continue_from_previous=False))
  warmups.append(dict(id=key,timing=t,meta=r['segment_meta'][0]));print('WARMUP',key,flush=True)
 (a.out_dir/'warmups.json').write_text(json.dumps(warmups,ensure_ascii=False,indent=2))
 rows=[]
 def run(key,zh,text,seed,steps,frames):
  r,t=stream(a.base_url,dict(text=text,num_frames=frames,sampling_steps=steps,seed=seed,continue_from_previous=False))
  stem=f'{key}_n{frames}_steps{steps}_s{seed}'
  np.save(a.out_dir/(stem+'.npy'),r)
  np.savez_compressed(a.out_dir/(stem+'_native.npz'),rot6d=r['native_rot6d'][0],trans=r['transl'][0],fps=30)
  row=dict(id=stem,action=key,chinese=zh,text=text,seed=seed,steps=steps,frames=frames,timing=t,meta=r['segment_meta'][0],metrics=characterize(r,key));rows.append(row)
  with (a.out_dir/'results.jsonl').open('a') as log:log.write(json.dumps(row,ensure_ascii=False)+'\n')
  print(stem,'HTTP',round(t['total_s'],3),'model',round(row['meta']['aits_model_s'],3),flush=True)
 for seed in [0,1,2]:
  for i,(key,zh,text) in enumerate(PROMPTS):
   order=[50,16,8];offset=(seed+i)%3;order=order[offset:]+order[:offset]
   for steps in order:run(key,zh,text,seed,steps,90)
 for key,zh,text in PROMPTS[3:]:
  for steps in [50,16,8]:run(key,zh,text,0,steps,120)
 print('HY_AUDIT_COMPLETE',len(rows),flush=True)

if __name__=='__main__':main()
