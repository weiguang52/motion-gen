"""Small exploratory CFG/state-text probes, separate from the frozen side audit."""
import argparse,json
from pathlib import Path
import numpy as np
from serve.test_dart_daily import stream,metrics
from serve.benchmark_hand_guard import whole_clip_score


def combine(parts):
    r=dict(parts[0]);r['motion']=np.concatenate([x['motion'] for x in parts],axis=-1);r['lengths']=np.array([r['motion'].shape[-1]])
    for key in ('local_rot_mats','head_rot_mats','left_wrist_rot_mats','right_wrist_rot_mats','global_orient','transl'):r[key]=np.concatenate([x[key] for x in parts],axis=1)
    r['robot']={k:np.concatenate([x['robot'][k] for x in parts],axis=1) for k in ('root_pos','root_rot_ang','root_yaw')};r['robot']['joints_xyz']=r['motion']
    return r


def main():
 p=argparse.ArgumentParser();p.add_argument('--variant',choices=['babel','humanml3d'],required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--out_dir',type=Path,required=True);a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True);base=f'http://127.0.0.1:{a.port}';rows=[]
 for seed in [40,41,42]:
  for cfg in [5,7.5]:
   text='waves left hand' if a.variant=='babel' else 'a person raises their left hand and waves.'
   r,t=stream(base,dict(text=text,motion_length=3,reset_session=True,seed=seed,hand_guard=True,hand_guard_block_primitives=4,guidance_scale=cfg))
   key=f'cfg_s{seed}_{cfg}';np.save(a.out_dir/(key+'.npy'),r);rows.append(dict(id=key,type='cfg',seed=seed,cfg=cfg,text=text,score=whole_clip_score(r,'left','wave'),timing=t))
 for seed in [50,51,52]:
  for explicit in [False,True]:
   sit='sits down on the floor' if a.variant=='babel' else 'a person sits down on the floor.'
   wave=('sits on floor and waves right hand' if explicit else 'waves right hand') if a.variant=='babel' else ('a person remains seated on the floor and waves their right hand.' if explicit else 'a person waves their right hand.')
   first,_=stream(base,dict(text=sit,motion_length=8,reset_session=True,seed=seed,hand_guard=True,hand_guard_block_primitives=4))
   second,t=stream(base,dict(text=wave,motion_length=3,seed=seed,hand_guard=True,hand_guard_block_primitives=4))
   r=combine([first,second]);key=f'state_s{seed}_explicit{int(explicit)}';np.save(a.out_dir/(key+'.npy'),r)
   rows.append(dict(id=key,type='state_prefix',seed=seed,explicit=explicit,text=wave,anchor_pelvis_m=float(first['motion'][0,0,1,-1]),wave_metrics=metrics(second),score=whole_clip_score(second,'right','wave'),timing=t))
 (a.out_dir/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2));print('EXTRAS_COMPLETE',a.variant,flush=True)

if __name__=='__main__':main()
