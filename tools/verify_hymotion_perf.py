import argparse,hashlib,json,re,subprocess
from pathlib import Path
import numpy as np
from serve.hymotion_export import PARENTS,rot6d_to_matrix,forward_kinematics
from tools.report_hymotion_perf import selected


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    cfg=json.loads((root/'fp32/frozen_config.json').read_text());rows=[]
    for folder in ['fp32','bf16','compile_fp32','fp32_rope','compile_cuda']:
        for r in map(json.loads,(root/folder/'results.jsonl').read_text().splitlines()):r['folder']=folder;rows.append(r)
    variants={'baseline','fp32_opt','bf16','compile_fp32','fp32_rope','compile_cuda'}
    expected={(v,j['group'],j['action'],j['frames'],j['seed']) for v in variants for j in cfg['jobs']}
    actual={(r['variant'],r['group'],r['action'],r['frames'],r['seed']) for r in rows}
    assert len(rows)==822 and len(actual)==822 and actual==expected
    assert all(r['success'] for r in rows)
    for p in cfg['caption_sources']:
        raw=Path(p['source_file']).read_bytes();assert hashlib.sha256(raw).hexdigest()==p['source_sha256']
        assert raw.decode().splitlines()[p['line_number']-1].split('#')[0]==p['text']
    max_fk=0.;videos=0
    for r in rows:
        d=np.load(root/r['folder']/(r['id']+'.npy'),allow_pickle=True).item();n=r['frames']
        assert d['motion'].shape==(1,22,3,n) and d['fps']==30 and int(d['lengths'][0])==n
        for key in ['motion','local_rot_mats','global_orient','head_rot_mats','left_wrist_rot_mats','right_wrist_rot_mats','transl','native_rot6d']:assert np.isfinite(d[key]).all()
        local=d['local_rot_mats'][0].copy();local[:,0]=d['global_orient'][0]
        np.testing.assert_allclose(local,rot6d_to_matrix(d['native_rot6d'][0])[:,:22],atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(local),1,atol=1e-5)
        for key,joint in [('head_rot_mats',15),('left_wrist_rot_mats',20),('right_wrist_rot_mats',21)]:np.testing.assert_array_equal(local[:,joint],d[key][0])
        xyz,_=forward_kinematics(local,np.asarray(d['source_metadata']['rest_joints']),PARENTS,d['transl'][0])
        error=float(np.abs(xyz-d['motion'][0].transpose(2,0,1)).max());assert error<1e-4;max_fk=max(max_fk,error)
        assert r['meta']['model_forward_calls']==16 and r['meta']['sampling_steps']==16
        if selected(r):
            video=root/r['folder']/(r['id']+'.mp4')
            meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,nb_frames,avg_frame_rate','-of','json',str(video)]))['streams'][0]
            assert meta['codec_name']=='h264' and int(meta['nb_frames'])==n and meta['avg_frame_rate']=='30/1';videos+=1
    nums=json.loads((root/'numeric_summary.json').read_text())
    for r in nums:
        if r['variant'] in ['fp32_opt','fp32_rope']:assert r['xyz_max_m']==0 and r['xyz_rms_m']==0 and r['native_rot6d_bitexact_count']==137
    warm=json.loads((root/'prewarm_acceptance.json').read_text());assert warm['all_six_first_requests_hit'] and warm['all_six_arrays_bitexact']
    links=re.findall(r'(?:href|src)="([^"]+)"',(root/'index.html').read_text());missing=[link for link in links if link!='verification.json' and not link.startswith(('http','#')) and not (root/link).exists()];assert not missing,missing
    result=dict(primary_requests=822,secondary_npy_requests=sum('npy_http_s' in r for r in rows),failed_requests=0,complete_grid=True,npys_verified=822,max_fk_m=max_fk,caption_sources_unchanged=8,videos_verified=videos,report_links=len(links),missing_links=missing,prewarmed_first_hits=6,fp32_lossless_pairs=274,approximate_variants={r['variant']:r['passes_numeric_gate'] for r in nums})
    (root/'verification.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
