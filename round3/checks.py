"""Compare actual optimizer updates. Do not rely solely on config or log tail."""
from itertools import zip_longest
import json
from pathlib import Path
import numpy as np
from round1.codec import check,sha256
from .protocol import ROOT,TRAIN,PACK,load_json,write

def audit():
    runs=[TRAIN/(a+'-pilot') for a in ('v2','hy')]
    a,b=[load_json(p/'verified.json') for p in runs]
    for k in ('future_frames','exposures','sample_order_sha256','distinct_sources','source_counts',
              'distinct_segments','slots','micro','accumulation','effective_batch','rank','lr','pack_sha256',
              'cases_sha256','seed','updates','action_exposures','skip_lr'):
        check(a[k]==b[k],'different training protocol '+k)
    pack=load_json(PACK/'round3.json')
    rows=pack['records']
    check(a['frames']==300 and b['frames']==360 and a['lora_layers']==16 and b['lora_layers']==12,
          'wrong motion layout or LoRA branch')
    check(a['updates']==2000 and a['effective_batch']==32 and a['pack_sha256']==sha256(PACK/'round3.json')
          and a['distinct_sources']==len({r['group'] for r in rows}) and a['distinct_segments']==len(rows),'wrong training amount')
    check(a['code']==b['code']==load_json(ROOT/'frozen_eval/protocol.json')['training_code'] and
          all(a['code'][k]==sha256(Path(__file__).resolve().parents[1]/(k+'.py'))
              for k in a['code']),'training code changed')
    total=0; ids=set()
    with (runs[0]/'steps.jsonl').open() as x,(runs[1]/'steps.jsonl').open() as y:
        for i,(r,s) in enumerate(zip_longest(x,y),start=1):
            u,v=json.loads(r),json.loads(s)
            check(u['step']==v['step']==i and u['samples']==v['samples'] and len(u['samples'])==32,
                  'window/mask mismatch')
            for m in (u,v):
                check(m['supervised']>0 and 0<m['grad_norm_before_clip'] and
                      np.isfinite([m['loss'],m['grad_norm_before_clip']]).all(),'invalid update')
            for sid,start,end,h,parts,mask in u['samples']:
                if mask:check(h<=mask[0]<mask[1]<=end-start,'time mask range')
                total+=end-start-h
                ids.add(sid)
    check(i==2000 and total==sum(a['future_frames'].values()) and ids=={r['id'] for r in rows},'missing records')
    probes={}
    for p,w in zip(runs,(a,b)):
        check(w['reload_exact'] and all(v>0 for v in w['changes'].values()),'reload/update mismatch')
        check(set(w['checkpoints'])=={'500','1000','2000'},'checkpoint count')
        for step in (500,1000,2000):
            d=load_json(p/f'probe_{step:04d}.json')
            check(d['delta_sha256']==sha256(p/f'adapter_{step:04d}.npz')==w['checkpoints'][str(step)]
                  and d['disabled_max']==d['leak_max']==0 and min(d['support_max'],d['enabled_max'])>0,'probe')
            probes[(w['arm'],step)]=d
    for step in (500,1000,2000):
        for key in ('order','future_frames'):
            check(probes['hy',step][key]==probes['v2',step][key],'intermediate mismatch')
    info=dict(steps=i,slots=i*32,frames=total,pools=a['future_frames'],sha256=a['sample_order_sha256'],
              pack=a['pack_sha256'],delta={q['arm']:q['checkpoints']['2000'] for q in (a,b)},
              support={arm:[probes[arm,k]['support_max'] for k in (500,1000,2000)] for arm in ('hy','v2')})
    print('PAIRED TRAINING',i,total,info['support'])
    return info
if __name__=='__main__':
    write(ROOT/'training_audit.json',audit())
