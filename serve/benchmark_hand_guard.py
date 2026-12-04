"""Paired real-model unilateral-hand audit; final-clip score is independent of guard."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
from serve.test_dart_daily import stream

PROMPTS=[('wave_left','挥左手','waves left hand','a person raises their left hand and waves.','left','wave'),('wave_right','挥右手','waves right hand','a person raises their right hand and waves.','right','wave'),('raise_left','举左臂','raises left arm','a person raises their left arm above their head.','left','raise'),('raise_right','举右臂','raises right arm','a person raises their right arm above their head.','right','raise')]


def whole_clip_score(result, expected, action):
    x=result['motion'][0].transpose(2,0,1).astype(float)
    # A separate, fixed whole-clip criterion; not assess_hand's score or threshold.
    features={}
    for side,shoulder,wrist in [('left',16,20),('right',17,21)]:
        rel=x[:,wrist]-x[:,shoulder]
        features[side]=dict(travel_m=float(np.linalg.norm(np.diff(rel,axis=0),axis=1).sum()),max_y_m=float(rel[:,1].max()),range_y_m=float(np.ptp(rel[:,1])))
    other='left' if expected=='right' else 'right';a,b=features[expected],features[other]
    active=a['travel_m']>=.20 if action=='wave' else a['range_y_m']>=.15
    correct=bool(active and a['travel_m']>=1.25*b['travel_m'] and a['max_y_m']>=b['max_y_m']+.05)
    return dict(success=correct,active=bool(active),features=features)


def main():
    p=argparse.ArgumentParser();p.add_argument('--base_url',required=True);p.add_argument('--variant',choices=['babel','humanml3d'],required=True);p.add_argument('--out_dir',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=list(range(20)));p.add_argument('--cfg',type=float,default=5);p.add_argument('--block',type=int,default=1);args=p.parse_args()
    root=args.out_dir;root.mkdir(parents=True,exist_ok=True)
    config=dict(variant=args.variant,seeds=args.seeds,prompts=PROMPTS,seconds=3,cfg=args.cfg,block=args.block,retries=3,guard_margin=.12,score='wave: expected travel>=.20m; raise: expected Y range>=.15m; both require travel>=1.25*opposite and max wrist-shoulder Y>=opposite+.05m',paired_order='alternates by seed+prompt index; reset and same seed each request',acceptance='paired gain>=10pp and McNemar exact p<.05; additionally report seed-cluster sign permutation p, no human semantic success claim')
    (root/'frozen_config.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
    with (root/'results.jsonl').open('w') as log:
        for seed in args.seeds:
            for i,(key,zh,babel,hml,expected,action) in enumerate(PROMPTS):
                for guard in ([False,True] if (seed+i)%2==0 else [True,False]):
                    text=babel if args.variant=='babel' else hml
                    r,timing=stream(args.base_url,dict(text=text,motion_length=3,session_id='guard-audit',reset_session=True,seed=seed,hand_guard=guard,hand_guard_retries=3,guidance_scale=args.cfg,hand_guard_block_primitives=args.block))
                    stem=f'{key}_s{seed:02d}_g{int(guard)}'
                    np.save(root/(stem+'.npy'),r)
                    meta=r['segment_meta']
                    row=dict(id=stem,prompt_id=key,chinese=zh,text=text,seed=seed,guard=guard,cfg=args.cfg,score=whole_clip_score(r,expected,action),timing=timing,total_retries=sum(x['retries_used'] for x in meta),triggered_chunks=sum(x['hand_guard_triggered'] for x in meta),fallback_chunks=sum(x['fallback'] for x in meta),ambiguous_chunks=sum(x.get('ambiguous',False) for x in meta),max_joint_step_m=float(np.linalg.norm(np.diff(r['motion'][0].transpose(2,0,1),axis=0),axis=-1).max()))
                    log.write(json.dumps(row,ensure_ascii=False)+'\n');log.flush()
                    print(stem,row['score']['success'],row['total_retries'],round(timing['total_s'],3),flush=True)
    print('AUDIT_COMPLETE',args.variant,flush=True)

if __name__=='__main__':main()
