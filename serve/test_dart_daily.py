"""Reproducible real HTTP DART smoke/quality probes; not physical robot approval."""
import argparse
import io
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np
from serve.dart_backend import pack_chunks

ACTIONS = [
 ('stand','站立保持','stands still','a person stands still.'),
 ('nod','点头','nods head','a person nods their head up and down.'),
 ('shake','摇头','shakes head','a person shakes their head from side to side.'),
 ('wave_right','挥右手','waves right hand','a person raises their right hand and waves.'),
 ('wave_left','挥左手','waves left hand','a person raises their left hand and waves.'),
 ('raise','举双手','raises both arms','a person raises both arms above their head.'),
 ('clap','拍手','claps hands','a person claps their hands repeatedly.'),
 ('point','向右指','points to the right','a person points to the right with their right arm.'),
 ('walk','向前走','walks forward','a person walks forward.'),
 ('turn','转身','turns around','a person turns around.'),
 ('sit','坐在地上','sits down on the floor','a person sits down on the floor.'),
 ('seated_wave','坐地挥手（从站立开始）','sits on floor and waves right hand','a person sits on the floor and waves their right hand.'),
]


def stream(base,payload):
    req=Request(base+'/generate_stream',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    chunks=[]; arrivals=[]; start=time.perf_counter()
    with urlopen(req,timeout=120) as response:
        for line in response:
            c=json.loads(line);chunks.append(c);arrivals.append(time.perf_counter()-start)
    result=pack_chunks(chunks)
    return result,dict(first_packet_s=arrivals[0],total_s=arrivals[-1],equivalent_fps=int(result['lengths'][0])/arrivals[-1],chunk_arrivals_s=arrivals,chunks=len(chunks),last_chunk_frames=chunks[-1]['segment_frames'])


def metrics(r):
    xyz=r['motion'][0].transpose(2,0,1)
    mats=r['local_rot_mats'][0]
    eye=np.eye(3)
    errors=np.max(np.abs(np.swapaxes(mats,-1,-2)@mats-eye))
    pelvis=xyz[:,0]
    return dict(frames=len(xyz),fps=r['fps'],finite=bool(np.isfinite(xyz).all() and np.isfinite(mats).all()),orthogonality_error=float(errors),rotation_det_min=float(np.linalg.det(mats).min()),pelvis_height_min=float(pelvis[:,1].min()),pelvis_height_max=float(pelvis[:,1].max()),root_displacement_m=float(np.linalg.norm(pelvis[-1]-pelvis[0])),max_frame_joint_step_m=float(np.linalg.norm(np.diff(xyz,axis=0),axis=-1).max()),right_hand_travel_relative_torso_m=float(np.linalg.norm(np.diff(xyz[:,21]-xyz[:,9],axis=0),axis=-1).sum()),left_hand_travel_relative_torso_m=float(np.linalg.norm(np.diff(xyz[:,20]-xyz[:,9],axis=0),axis=-1).sum()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--base_url',required=True);p.add_argument('--variant',choices=['babel','humanml3d'],required=True);p.add_argument('--out_dir',required=True);args=p.parse_args()
    out=Path(args.out_dir);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for key,zh,babel,hml in ACTIONS:
        text=babel if args.variant=='babel' else hml
        r,timing=stream(args.base_url,dict(text=text,motion_length=3,session_id='daily-'+key,reset_session=True))
        np.save(out/(key+'.npy'),r)
        rows.append(dict(id=key,chinese=zh,text=text,metrics=metrics(r),timing=timing))
        print(key,rows[-1]['metrics']['frames'],round(timing['total_s'],3),flush=True)
    fps=rows[0]['metrics']['fps']
    stages=[('stand','站立', 'stands still','a person stands still.'),('nod','点头','nods head','a person nods their head.'),('wave','挥右手','waves right hand','a person waves their right hand.'),('sit','坐到地上','sits down on floor','a person sits down on the floor.'),('hold_wave','坐地挥手','sits on floor and waves right hand','a person remains seated on the floor and waves their right hand.')]
    parts=[]; boundaries=[]
    for i,(key,zh,b,h) in enumerate(stages):
        r,timing=stream(args.base_url,dict(text=b if args.variant=='babel' else h,motion_length=3,session_id='continuous',reset_session=i==0))
        np.save(out/('sequence_'+key+'.npy'),r)
        if parts:
            before=parts[-1]['motion'][0,...,-1];after=r['motion'][0,...,0]
            boundaries.append(dict(stage=key,pelvis_jump_m=float(np.linalg.norm(after[0]-before[0])),max_joint_jump_m=float(np.linalg.norm(after-before,axis=1).max())))
        parts.append(r)
    combined=dict(parts[0]);combined['motion']=np.concatenate([x['motion'] for x in parts],axis=-1);combined['lengths']=np.array([fps*15]);combined['text']=[[s[2 if args.variant=='babel' else 3] for s in stages]]
    for key in ('local_rot_mats','head_rot_mats','left_wrist_rot_mats','right_wrist_rot_mats','global_orient','transl'):combined[key]=np.concatenate([x[key] for x in parts],axis=1)
    combined['robot']={k:np.concatenate([x['robot'][k] for x in parts],axis=1) for k in ('root_pos','root_rot_ang','root_yaw')};combined['robot']['joints_xyz']=combined['motion']
    np.save(out/'continuous.npy',combined)
    # Same timeline in one request, versus the five-request session above.
    texts=[]
    for stage in stages:texts += [stage[2 if args.variant=='babel' else 3]]*12
    dynamic,timing=stream(args.base_url,dict(texts=texts,session_id='timeline',reset_session=True))
    np.save(out/'dynamic_timeline.npy',dynamic)
    (out/'metrics.json').write_text(json.dumps(dict(variant=args.variant,actions=rows,sequence_boundaries=boundaries,sequence_metrics=metrics(combined),dynamic_timing=timing),indent=2,ensure_ascii=False))
    print('COMPLETE',args.variant,flush=True)

if __name__=='__main__':main()
