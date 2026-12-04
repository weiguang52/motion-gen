import argparse,json
from pathlib import Path
import numpy as np
from serve.hymotion_export import rot6d_to_matrix,forward_kinematics


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();rows=[json.loads(line) for line in (a.root/'audit/results.jsonl').read_text().splitlines()];assert len(rows)==51,len(rows)
 count=0;error=0.
 for row in rows:
  r=np.load(a.root/'audit'/(row['id']+'.npy'),allow_pickle=True).item();n=row['frames']
  assert r['backend']=='hymotion_lite' and r['fps']==30 and r['motion'].shape==(1,22,3,n)
  assert r['lengths'].tolist()==[n]
  for key in ['motion','local_rot_mats','global_orient','native_rot6d','head_rot_mats','left_wrist_rot_mats','right_wrist_rot_mats']:assert np.isfinite(r[key]).all(),key
  rot=rot6d_to_matrix(r['native_rot6d'][0]);sm=r['source_metadata']
  xyz,_=forward_kinematics(rot[:,:22],np.array(sm['rest_joints']),np.array(sm['parents']),r['transl'][0])
  diff=float(np.max(np.abs(xyz-r['motion'][0].transpose(2,0,1))));error=max(error,diff)
  assert diff<1e-5
  for key,joint in [('head_rot_mats',15),('left_wrist_rot_mats',20),('right_wrist_rot_mats',21)]:np.testing.assert_allclose(r[key][0],rot[:,joint],atol=1e-6)
  assert np.max(np.abs(np.swapaxes(rot,-1,-2)@rot-np.eye(3)))<1e-4
  assert np.min(np.linalg.det(rot))>.9999
  meta=r['segment_meta'][0]
  assert meta['model_forward_calls']==row['steps']
  assert meta['disable_rewrite'] and meta['disable_duration_est'] and meta['num_seeds']==1
  assert not meta['text_cache_hit'] and not meta['text_cache_enabled']
  assert meta['fk_reference_max_abs_m']<1e-4
  assert not r['continuation_supported'] and r['streaming_mode']=='whole_sequence'
  count+=1
 (a.root/'verification.json').write_text(json.dumps(dict(files_checked=count,fk_recompute_max_abs_m=error,steps_count_verified=True,uncached_text_verified=True,nan_and_rotation_checks=True),indent=2));print('HY_VERIFIED',count,error)

if __name__=='__main__':main()
