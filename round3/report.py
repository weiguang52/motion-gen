"""Rebuild the private results from authenticated pair archives. No input labels are edited."""
import base64,csv,json,os,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from round1.codec import check,decode272,decode201,sha256
from .metrics import measure
from .protocol import ROOT,MODELS,plan,bins,load_json,ACTIONS
from .checks import audit

def dump(path,obj):
    tmp=path.with_suffix('.working')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2,
                  default=lambda v:v.item() if isinstance(v,np.generic) else str(v))
    os.replace(tmp,path)

def pose(c):
    r=c['pose_mats']
    head=r[:,0]@r[:,3]@r[:,6]@r[:,9]@r[:,12]@r[:,15]
    j=c['joints']
    point=j[:,15]+head[:,:,2]*.134+head[:,:,1]*.036
    up=j[:,15]+head[:,:,1]*.125
    return np.concatenate([j,point[:,None],up[:,None]],axis=1)

def collect(rows,past,out):
    f=ROOT/'frozen_eval/protocol.json'
    plan0=load_json(f)
    check(plan0['rows']==rows and all(sha256(Path(__file__).parent/k)==v
          for k,v in plan0['sources'].items()),'frozen protocol changed')
    variants={arm:ROOT/'predictions'/arm for arm in ('v2','hy')}
    auth={arm:load_json(p/'complete.json') for arm,p in variants.items()}
    mb=auth['v2']['batch']
    check(all(a['batch']==mb and a['manifest']==sha256(f) and a['per_model']==760 for a in auth.values()),
          'model outputs not matched')
    (out/'poses').mkdir(parents=True,exist_ok=True)
    scores={m:{} for m in MODELS}
    residuals={m:[] for m in MODELS}
    prefix_max={m:0. for m in MODELS}
    counts=Counter()
    started=time.monotonic()
    for i,(h,n,rr) in enumerate(bins(rows,mb)):
        moves={r['case_id']:[] for r in rr}
        for arm,path in variants.items():
            piece=path/f'pack_{i:03d}.npz'
            check(sha256(piece)==auth[arm]['files'][piece.name],'changed generation archive')
            with np.load(piece,allow_pickle=False) as z:
                check(z['ids'].tolist()==[r['case_id'] for r in rr],'case mismatch')
                for k,suffix in [('base','base'),('adapt','2k')]:
                    m=arm+'_'+suffix
                    xs=z[k]
                    for x,r in zip(xs,rr):
                        cid=r['case_id']
                        check(cid not in scores[m] and len(x)==h+n,'duplicate or wrong length')
                        hist=past[r['prefix_id']] if h else past['P01']
                        rig=hist['rest_joints']
                        if h:check(np.array_equal(x[:h],hist[arm]),'changed raw history')
                        c=decode201(x,rig) if arm=='hy' else decode272(x,rig,hist if h else None)
                        if h:
                            drift=float(np.max(np.abs(c['joints'][:h]-hist['joints'])))
                            prefix_max[m]=max(prefix_max[m],drift)
                            check(drift<5e-5,'prefix decode')
                            residuals[m].append(np.linalg.norm(c['position_residual'][h:],axis=-1).ravel()*1000)
                        scores[m][cid]=measure(c,r)
                        moves[cid].append(pose(c))
                        counts[m]+=1
        for cid,a in moves.items():
            body=np.array(a)
            check(body.shape==(4,h+n,24,3) and np.isfinite(body).all(),'display data')
            scale=1000 if abs(body).max()<32.75 else 100
            check(abs(body).max()*scale<32767,'unrepresentable display')
            data=base64.b64encode(np.rint(body*scale).astype('<i2').tobytes()).decode('ascii')
            (out/'poses'/(cid+'.js')).write_text(f'loadBody("{cid}",{scale},"{data}");\n')
        if i%10==0:print('scored',i,counts['hy_2k'],round(time.monotonic()-started,1),flush=True)
    check(all(counts[m]==760 for m in MODELS),'incomplete')
    fk={}
    for m,rs in residuals.items():
        e=np.concatenate(rs)
        fk[m]=dict(count=len(e),mean=float(e.mean()),p50=float(np.median(e)),p95=float(np.percentile(e,95)),max=float(e.max()))
    return scores,fk,prefix_max

def paired(parts,seed=904):
    """Shape model x cluster. Same resampling indices for every paired difference."""
    p=np.asarray(parts,dtype=float)
    ix=np.random.default_rng(seed).integers(0,p.shape[1],(10000,p.shape[1]))
    def summary(x):
        boot=x[ix].mean(axis=1)
        lo,lower,hi=np.quantile(boot,[.025,.05,.975])
        return [float(x.mean()),float(lo),float(hi),float(lower)]
    result={m:summary(x) for m,x in zip(MODELS,p)}
    for k,ib,ia in [('v2_delta',0,1),('hy_delta',2,3),('hy_minus_v2_2k',1,3),('hy_minus_v2_base',0,2)]:
        result[k]=summary(p[ia]-p[ib])
    return result

def stats(rows,S,fk,prefix_max):
    frozen=[r for r in rows if r['prefix_id']]
    extra=[r for r in rows if not r['prefix_id']]
    ids=lambda xs:[r['case_id'] for r in xs]
    byid={r['case_id']:r for r in rows}
    clusters=sorted({r['group'] for r in frozen})
    check(len(clusters)==8,'wrong clusters')
    pairs={}
    def report(k,subset,key,group='group'):
        gr=sorted({r[group] for r in subset})
        grouped=[[r for r in subset if r[group]==g] for g in gr]
        check(len(set(map(len,grouped)))==1,'imbalanced subset')
        p=[[np.mean([S[m][c][key] for c in ids(rows1)]) for rows1 in grouped] for m in MODELS]
        pairs[k]=dict(n=len(subset),clusters=len(gr),group=group,**paired(p))
    for kind,keys in [('express',['floor','action_ok','during_low','success','continuous_success']),
                      ('hold',['floor','still','success','continuous_success']),
                      ('rise',['success','transfer','immediate']),
                      ('all',['seam_deg_s','seam_ok','seam_root_m','seam_joint_m','yaw_deg','fk_mm','bad_ground','success','continuous_success'])]:
        subset=[r for r in frozen if kind in (r['condition'],'all')]
        for key in keys:report(kind+'_'+key,subset,key)
    side=[r for r in frozen if r['action'].endswith(('_l','_r'))]
    for key in ('side_ok','wrong_only','both_sides','exact_side_floor'):
        report('side_'+key,side,key)
    # The 8 source groups are all present for side-specific prompts (2 endpoint actions per group).
    for which in ('all','gestures','daily'):
        use=[r for r in extra if which=='all' or (r['action'] in dict(ACTIONS))==(which=='gestures')]
        report('no_prefix_'+which,use,'success','action')
    groups=defaultdict(dict)
    for r in frozen:groups[(r['prefix_id'],r['seed'])][r['condition']]=r['case_id']
    check(len(groups)==200 and all(len(p)==3 for p in groups.values()),'triplets')
    for key in ('all_three','continuous_three','stand_specificity','hold_rise','false_stand'):
        values=[]
        for m in MODELS:
            bygroup=defaultdict(list)
            for trip in groups.values():
                a,b,c=[S[m][trip[k]] for k in ('express','hold','rise')]
                if key=='all_three':x=all(r['success'] for r in (a,b,c))
                elif key=='continuous_three':x=all(r['continuous_success'] for r in (a,b,c))
                elif key=='hold_rise':x=b['success'] and c['success']
                elif key=='false_stand':x=(float(a['high_tail'])+float(b['high_tail']))*.5
                else:x=float(c['success'])-(float(a['high_tail'])+float(b['high_tail']))*.5
                bygroup[byid[trip['express']]['group']].append(float(x))
            values.append([np.mean(bygroup[k]) for k in clusters])
        pairs[key]=dict(n=200,clusters=8,group='group',**paired(values))
    out={}
    for m in MODELS:
        def distribution(ids,key):
            a=np.array([S[m][k][key] for k in ids],float)
            return dict(mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.quantile(a,.95)),max=float(a.max()))
        diag={k:distribution(ids(frozen),k) for k in ('seam_deg_s','seam_frame_deg_s','seam_joint_m','seam_root_m',
                                 'yaw_deg','yaw_max_deg','fk_mm','bad_ground','angular_p95','angular_peak','joint_speed95')}
        acts={}
        for action in sorted(set(r['action'] for r in rows)):
            for kind,ss in [('pref',frozen),('no',extra)]:
                keys=ids([r for r in ss if r['action']==action])
                if not keys:continue
                acts[kind+'_'+action]=dict(n=len(keys),**{k:sum(bool(S[m][c][k]) for c in keys)
                    for k in ('floor','success','continuous_success','action_ok','side_ok','transfer','wrong_only','both_sides')
                    if k in S[m][keys[0]]})
        durations={}
        for n in (90,180):
            for cond in ('express','hold','rise','no_prefix'):
                keys=ids([r for r in rows if r['condition']==cond and r['future_frames']==n])
                durations[f'{cond}_{n}']=[sum(int(S[m][c]['success']) for c in keys),len(keys)]
        out[m]=dict(diagnostics=diag,actions=acts,duration=durations,all_fk=fk[m],
                    prefix_max_m=prefix_max[m],no_prefix_fk=distribution(ids(extra),'fk_mm'))
    ranking=load_json(ROOT/'frozen_eval/protocol.json')['ranking']
    keys=('express_continuous_success','hold_continuous_success','rise_transfer','no_prefix_all')
    weights=[ranking[k] for k in ('continuous_expression','continuous_still','continuous_rise','single_segment')]
    check(np.isclose(sum(weights),1.),'ranking weights')
    def primary(model):
        return sum(w*pairs[key][model][0] for key,w in zip(keys,weights))
    return dict(paired=pairs,models=out,ranking={m:primary(m) for m in MODELS})

def csvout(target,rows,scores):
    fields=sorted(set().union(*(q.keys() for s in scores.values() for q in s.values())))
    with target.open('w',newline='',encoding='utf-8-sig') as f:
        names=['model','case_id','condition','action','prefix_id','seed','future_frames','prompt']+fields
        wr=csv.DictWriter(f,fieldnames=names,extrasaction='ignore')
        wr.writeheader()
        for r in rows:
            for m in MODELS:wr.writerow(dict(model=m,**r,**scores[m][r['case_id']]))

def main():
    out=ROOT/'review'
    rows,past=plan()
    check(audit()==load_json(ROOT/'training_audit.json'),'training evidence')
    sc,fk,err=collect(rows,past,out)
    dump(ROOT/'scores.json',sc)
    rep=stats(rows,sc,fk,err)
    dump(ROOT/'statistics.json',rep)
    csvout(out/'automatic_scores.csv',rows,sc)
    print('RESULTS',MODELS,'v2_delta','hy_delta')
    for k,w in rep['paired'].items():
        print(k,w['n'],' '.join(f"{w[m][0]:.4f}" for m in (*MODELS,'v2_delta','hy_delta')))
    print('SCORES_OK',flush=True)
if __name__=='__main__':main()
