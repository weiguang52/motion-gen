"""Validate issue7 artifacts, source captions, step counts, FK and report links."""
import argparse,hashlib,json,re,subprocess
from pathlib import Path
import numpy as np
from serve.hymotion_export import rot6d_to_matrix,forward_kinematics

def main():
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);a=ap.parse_args();root=a.root.resolve()
    statuses=[];count=0;max_fk=0.;cfg_errors=[]
    for parent in (root,root/'humanml'):
        for directory in parent.iterdir():
            if not directory.is_dir() or not (directory/'status.json').exists():continue
            status=json.loads((directory/'status.json').read_text());statuses.append(status)
            if not status.get('complete'):
                assert directory.name in ('linear_fp16','linear_fp16_compile'),status
                continue
            rows=[json.loads(x) for x in (directory/'results.jsonl').read_text().splitlines()]
            expected=120 if parent.name=='humanml' else 55;assert len(rows)==expected
            for row in rows:
                value=np.load(directory/(row['stem']+'.npy'),allow_pickle=True).item();n=row['frames'];count+=1
                assert value['motion'].shape==(1,22,3,n) and value['fps']==30 and int(value['lengths'][0])==n
                for key in ('motion','native_rot6d','local_rot_mats','global_orient','transl'):assert np.isfinite(value[key]).all()
                meta=value['segment_meta'][0];steps=int(status['config'].get('STEPS','16'));assert meta['sampling_steps']==meta['model_forward_calls']==steps
                assert meta['evaluated_branches']==2*steps-meta['cfg_tail']
                source=value['source_metadata'];rotation=rot6d_to_matrix(value['native_rot6d'][0])
                xyz,_=forward_kinematics(rotation,source['rest_joints'],source['parents'],value['transl'][0])
                error=float(np.abs(xyz-value['motion'][0].transpose(2,0,1)).max());max_fk=max(max_fk,error);assert error<1e-4,(directory,row['stem'],error)
                if 'difference' in row:
                    d=row['difference'];passes=d['xyz_max_m']<=.01 and d['xyz_rms_m']<=.002 and d['rotation_max_deg']<=1
                    if directory.name in ('gpu_post','gpu_compile','gpu_trim_compile','gpu_direct_compile','trim_preserve','trim_compile','strict_compile','direct'):assert passes
    assert len(statuses)==23 and count==1285,(len(statuses),count)
    captions=json.loads((root/'humanml/caption_sources.json').read_text())
    for item in captions:
        content=Path(item['source_file']).read_bytes();assert hashlib.sha256(content).hexdigest()==item['source_sha256']
        assert content.decode().splitlines()[item['line_number']-1].split('#')[0]==item['text']
    page=(root/'index.html').read_text();links=re.findall(r'(?:href|src)="([^"#]+)"',page);missing=[]
    for link in links:
        if '://' in link:continue
        if link=='verification.json':continue
        if not (root/link).is_file():missing.append(link)
    assert not missing,missing
    videos=list((root/'videos').glob('*.mp4'));assert len(videos)==126,len(videos)
    for video in videos:
        result=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames,r_frame_rate','-of','json',str(video)],capture_output=True,text=True,check=True)
        stream=json.loads(result.stdout)['streams'][0];assert stream['r_frame_rate']=='30/1'
        assert int(stream['nb_frames'])==(360 if '_n360_' in video.stem else 90)
    production=json.loads((root/'production_verification.json').read_text());assert production['unchanged']
    result=dict(configurations=len(statuses),primary_requests=1045,humanml_requests=240,total_requests=count,expected_failed_probe_configs=['linear_fp16','linear_fp16_compile'],max_independent_fk_error_m=max_fk,source_captions_unchanged=len(captions),videos=len(videos),report_links=len(links),missing_links=missing,production_changed=False,manual_review='pending owner confirmation; see visual_review.json for recorded inspection')
    (root/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print('VERIFICATION_OK',result)
if __name__=='__main__':main()
