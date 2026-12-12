"""Frozen, deterministic offline comparison. Prefix input never includes the future."""
from pathlib import Path
import json,os,sys
from collections import Counter
import numpy as np
from round1.benchmark import verify, SEEDS, ACTIONS, CASES_DIGEST, HISTORY
from round1.codec import sha256, read_npz, check
from round1.prepare import load_json

ROOT=Path(os.environ['Q'])
TRAIN=ROOT/os.environ['R3_TRAIN']
CB=Path(os.environ['CB'])
DATA=Path(os.environ['D272'])
PACK=ROOT/'trainpack'
MODELS=('v2_base','v2_2k','hy_base','hy_2k')
EXTRA=(('walk','walks forward at a normal pace'),
       ('jump','jumps up with both feet and lands'),
       ('left','turns to their left'),
       ('right','turns to their right'),
       ('sit','stands upright and sits down on the floor'),
       ('bow','bends forward at the waist and straightens back up'))
HYPER={'hy':dict(steps=16,cfg=5.,sampler='Euler velocity'),
       'v2':dict(steps=50,cfg=2.5,sampler='spaced DDPM logSNR x0 fixed_small')}
def write(path,x):
    with path.open('x',encoding='utf8') as f:
        json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False)
def plan():
    cases,sources=verify(DATA,CB/'frozen_v1')
    aux=[]
    for k,phrase in ACTIONS+EXTRA:
        for n in (90,180):
            for seed in SEEDS:
                aux.append(dict(action=k,prompt='A person '+phrase+'.',seed=seed,condition='no_prefix',
                                case_id=f'N-{k}-{n}-{seed}',future_frames=n,fps=30,group=k,prefix_id=''))
    check(len({r['case_id'] for r in cases+aux})==760,'case collision')
    spec=load_json(CB/'prefixes/manifest.json')
    check(spec['cases_sha256']==CASES_DIGEST and len(spec['records'])==40,'prefix lock')
    saved={}
    for e in spec['records']:
        k=e['prefix_id']
        path=CB/'prefixes'/(k+'.npz')
        check(k not in saved and sha256(path)==e['sha256'],'prefix digest')
        data=read_npz(path)
        check(data['hy'].shape==(20,201) and data['v2'].shape==(20,272),'prefix length')
        saved[k]=data
        subset=[t for t in cases if t['prefix_id']==k]
        check(len(subset)==15 and all(t['group']==e['source_group'] and t['prefix_sha256']==e['prefix_sha256']
                                       and t['end']==e['end'] for t in subset),'wrong prefix')
    return cases+aux,saved
def bins(rows,batch):
    for h in (20,0):
        for n in (90,180):
            group=[r for r in rows if r['future_frames']==n and bool(r['prefix_id'])==bool(h)]
            for i in range(0,len(group),batch):
                yield h,n,group[i:i+batch]

def save_protocol(previous):
    rows,past=plan()
    old=load_json(previous)
    check(rows==old['rows'] and HYPER==old['hyper'] and
          sha256(CB/'prefixes/manifest.json')==old['prefixes_sha256']
          and old['sources']['metrics.py']==sha256(Path(__file__).parent/'metrics.py'),
          'not the same cases, metrics or sampling schedule')
    a,b=[load_json(TRAIN/(k+'-load')/'checked.json') for k in ('v2','hy')]
    check(a['sequence']==b['sequence'] and a['code']==b['code'] and
          a['pack_sha256']==b['pack_sha256']==sha256(PACK/'round3.json'),
          'preflight disagreement')
    f=ROOT/'frozen_eval'
    f.mkdir(exist_ok=False)
    write(f/'protocol.json',dict(bench=CASES_DIGEST,prefixes_sha256=sha256(CB/'prefixes/manifest.json'),
          training_pack=a['pack_sha256'],models=MODELS,hyper=HYPER,precision='FP32',
          padding='HY 360 motion frames with valid mask; v2 native length. Same valid noise per seed.',
          inpaint='clean 20 observed frames at all steps; all future coordinates predicted',
          state='from observed history only, intent from text, no labels at inference',
          seed_rule='future = seed, history always clean',
          scored='rotation FK without smoothing, IK, grounding, leg locking or tail clamping',
          control='adaptive zero-initialized skip on predicted x0 or velocity, no future clamp',
          ranking={'continuous_expression':.50,'continuous_still':.20,'continuous_rise':.20,
                   'single_segment':.10},
          bootstrap=dict(seed=904,groups=8,draws=10000,level=.95),extra=EXTRA,rows=rows,
          previous_sha256=sha256(previous),training_code=a['code'],
          sources={k:sha256(Path(__file__).parent/k) for k in
                   ('protocol.py','metrics.py','sample.py','control.py','intent.py')}))
    print('EVAL_FROZEN',sha256(f/'protocol.json'),len(past),Counter(r['condition'] for r in rows))

if __name__=='__main__':
    save_protocol(Path(sys.argv[1]))
