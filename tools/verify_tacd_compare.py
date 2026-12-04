import argparse,json,re,subprocess
from pathlib import Path
import numpy as np
from serve.hymotion_export import rot6d_to_matrix,forward_kinematics,PARENTS
from tools.report_tacd_compare import selected


def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);a=ap.parse_args();root=a.root
    cfg=json.loads((root/'frozen_config.json').read_text());rows=[json.loads(x) for x in (root/'results.jsonl').read_text().splitlines()]
    assert len(rows)==274 and len({r['id'] for r in rows})==274
    expected={(b,'humanml',p['id'],n,seed) for b in ['hy16','tacd8'] for p in cfg['humanml_prompts'] for n in [60,120,180,240,360] for seed in [10,20,30]}
    expected|={(b,'daily',p[0],90,seed) for b in ['hy16','tacd8'] for p in cfg['daily_prompts'] for seed in [0,1,2]}
    expected|={(b,'daily',act,120,0) for b in ['hy16','tacd8'] for act in ['sit','seated_wave']}
    actual={(r['backend'],r['group'],r['action'],r['frames'],r['seed']) for r in rows}
    assert actual==expected
    import hashlib
    for p in cfg['humanml_prompts']:
        raw=Path(p['source_file']).read_bytes();assert hashlib.sha256(raw).hexdigest()==p['source_sha256']
        assert raw.decode().splitlines()[p['line_number']-1].split('#')[0]==p['text']
    failures=[r for r in rows if not r['success']];errors=[];videos=0
    for row in rows:
        if not row['success']:continue
        d=np.load(root/(row['id']+'.npy'),allow_pickle=True).item();n=row['frames']
        assert d['motion'].shape==(1,22,3,n) and d['fps']==30 and int(d['lengths'][0])==n
        assert d['backend']==('hymotion_lite' if row['backend']=='hy16' else 'tacd_hymotion_lite')
        for key in ['local_rot_mats','global_orient','head_rot_mats','left_wrist_rot_mats','right_wrist_rot_mats','native_rot6d','transl']:assert np.isfinite(d[key]).all()
        local=d['local_rot_mats'][0].copy();local[:,0]=d['global_orient'][0]
        np.testing.assert_allclose(local,rot6d_to_matrix(d['native_rot6d'][0])[:,:22],atol=1e-5)
        np.testing.assert_allclose(local.transpose(0,1,3,2)@local,np.broadcast_to(np.eye(3),local.shape),atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(local),1,atol=1e-5)
        for key,j in [('head_rot_mats',15),('left_wrist_rot_mats',20),('right_wrist_rot_mats',21)]:np.testing.assert_array_equal(d[key][0],local[:,j])
        rest=np.asarray(d['source_metadata']['rest_joints']);xyz,_=forward_kinematics(local,rest,PARENTS,d['transl'][0])
        err=float(np.abs(xyz-d['motion'][0].transpose(2,0,1)).max());assert err<1e-4;errors.append(err)
        assert d['segment_meta'][0]['model_forward_calls']==row['steps']
        if selected(row):
            path=root/(row['id']+'.mp4')
            r=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,nb_frames,avg_frame_rate','-of','json',str(path)]))['streams'][0]
            assert r['codec_name']=='h264' and int(r['nb_frames'])==n and r['avg_frame_rate']=='30/1';videos+=1
    links=re.findall(r'(?:href|src)="([^"]+)"',(root/'index.html').read_text());missing=[]
    for link in links:
        if link!='verification.json' and not link.startswith(('http','#')) and not (root/link).exists():missing.append(link)
    assert not missing,missing
    result=dict(attempts=len(rows),successes=len(rows)-len(failures),failures=failures,npys_verified=len(errors),fk_max_abs_m=max(errors),videos_verified=videos,report_links=len(links),missing_links=missing,caption_sources_unchanged=8,distinct_configuration_grid=True)
    (root/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
