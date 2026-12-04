import argparse,hashlib,json
from pathlib import Path
import numpy as np
from serve.hymotion_export import rot6d_to_matrix,forward_kinematics


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
 config=json.loads((root/'audit/frozen_config.json').read_text());rows=[json.loads(x) for x in (root/'audit/results.jsonl').read_text().splitlines()]
 expected={(p['source_id'],d,s,seed) for p in config['prompts'] for d in config['durations_s'] for s in config['steps'] for seed in config['seeds']}
 actual={(r['source_id'],r['duration_s'],r['steps'],r['seed']) for r in rows};assert len(rows)==len(actual)==360 and expected==actual
 for p in config['prompts']:
  data=Path(p['source_file']).read_bytes();assert hashlib.sha256(data).hexdigest()==p['source_sha256'];assert data.decode().splitlines()[p['line_number']-1].split('#')[0]==p['caption']
 max_error=0.;source_error=0.;checked=0
 for row in rows:
  if not row['success']:continue
  result=np.load(root/'audit'/(row['id']+'.npy'),allow_pickle=True).item();n=row['duration_s']*30
  assert result['motion'].shape==(1,22,3,n) and result['lengths'].tolist()==[n] and result['fps']==30
  native=rot6d_to_matrix(result['native_rot6d'][0]);assert np.isfinite(native).all()
  assert np.max(np.abs(np.swapaxes(native,-1,-2)@native-np.eye(3)))<1e-4
  assert np.min(np.linalg.det(native))>.9999
  sm=result['source_metadata'];xyz,_=forward_kinematics(native[:,:22],np.array(sm['rest_joints']),np.array(sm['parents']),result['transl'][0]);error=float(np.max(np.abs(xyz-result['motion'][0].transpose(2,0,1))));assert error<1e-5;max_error=max(max_error,error)
  for key,index in [('head_rot_mats',15),('left_wrist_rot_mats',20),('right_wrist_rot_mats',21)]:np.testing.assert_allclose(result[key][0],native[:,index],atol=1e-6)
  meta=result['segment_meta'][0];assert meta['model_forward_calls']==row['steps'] and meta['mesh_batch_frames']==120
  assert not meta['text_cache_hit'] and not meta['text_cache_enabled'] and meta['disable_rewrite'] and meta['disable_duration_est'] and meta['num_seeds']==1
  assert meta['fk_reference_max_abs_m']<1e-4;source_error=max(source_error,meta['fk_reference_max_abs_m']);checked+=1
 data=dict(attempts=len(rows),successful_files_checked=checked,failed_requests=len(rows)-checked,source_captions_verified=8,dataset_files_unchanged=True,cartesian_grid_verified=True,fk_max_abs_m=max_error,upstream_lbs_max_abs_m=source_error)
 (root/'verification.json').write_text(json.dumps(data,indent=2));print('DURATION_VERIFIED',data)

if __name__=='__main__':main()
