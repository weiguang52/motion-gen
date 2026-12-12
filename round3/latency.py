"""Read-only, single request timing for actual adapters. No production service is started."""
import sys,time
import numpy as np
import torch
from round1.codec import check,decode201,decode272
from round3.protocol import ROOT,plan,write,load_json
from round3.sample import Runner,dup,validate_frozen

def clock():
    torch.cuda.synchronize()
    return time.perf_counter()
def run(arm):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    check(arm in ('hy','v2'),'unknown backend')
    torch.manual_seed(20261212)
    check(torch.cuda.device_count()==1,'require offline gpu only')
    rows,past=plan()
    validate_frozen(rows)
    locked=load_json(ROOT/'training_audit.json')
    runner=Runner(arm,rows)
    check(runner.delta==locked['delta'][arm],'wrong arm')
    torch.cuda.empty_cache()
    if arm=='hy':
        from hymotion.utils.loaders import load_object
        import yaml
        from round1.backends import _freeze
        opts=yaml.safe_load((runner.b.root/'config.yml').read_text())['train_pipeline_args']
        encoder=load_object(opts['text_encoder_module'],opts['text_encoder_cfg'])
        _freeze(encoder)
    else:
        txt=runner.b.model.text_conditioner
        txt.cache_text_embeddings=False
        txt.clear_cache()
    def encode(prompt):
        if arm=='hy':
            g,c,l=encoder.encode(text=[prompt])
            m=torch.arange(c.shape[1],device=c.device)[None]<l.to(c.device)[:,None]
            if c.shape[1]<128:
                missing=128-c.shape[1]
                c=torch.nn.functional.pad(c,(0,0,0,missing))
                m=torch.nn.functional.pad(m,(0,missing))
            g,c=g.float(),c.float()
            u,v=(a.expand_as(b) for a,b in zip(runner.null,(g,c)))
        else:
            z=runner.b.model.encode_text([prompt])
            m=~z['ctxt_mask']
            n=int(m.sum())
            g,c,m=z['vtxt'].transpose(0,1).float(),z['ctxt'][:n].transpose(0,1).float(),m[:,:n]
            u,v=torch.zeros_like(g),torch.zeros_like(c)
        return torch.cat((u,g)),torch.cat((v,c)),dup(m)
    seq=[r for r in rows if r['condition']=='express' and r['seed']==37]
    check(len(seq)==40,'wrong query sample')
    order=np.random.default_rng(20261212).permutation(len(seq)).tolist()
    seq=[seq[i] for i in order]
    logs=[]
    with torch.no_grad():
        for i,r in enumerate(seq[:4]+seq):
            h,n=20,r['future_frames']
            src=past[r['prefix_id']]
            for enabled in ([False,True] if i%2==0 else [True,False]):
                for hot in (False,True):
                    t0=clock()
                    if not hot:emb=encode(r['prompt'])
                    t1=clock()
                    raw=runner.draw([r],past,h,n,enabled,emb=emb)
                    t2=clock()
                    x=raw[0].cpu().numpy()
                    rig=src['rest_joints']
                    c=decode201(x,rig) if arm=='hy' else decode272(x,rig,src)
                    t3=clock()
                    if not hot:cold=x
                    else:check(np.allclose(cold,x,atol=1.e-4,rtol=1.e-5),'cache disagreement')
                    if i>=4:
                        logs.append(dict(case=r['case_id'],enabled=enabled,cached=hot,n=n,
                                   text=(t1-t0)*1000,denoise=(t2-t1)*1000,decode=(t3-t2)*1000,total=(t3-t0)*1000))
            if not (i%5):print('timing',arm,i,flush=True)
    runner.ad.remove()
    summary={}
    for enabled in (False,True):
        for hot in (False,True):
            for n in (90,180):
                g=[r for r in logs if (r['enabled'],r['cached'],r['n'])==(enabled,hot,n)]
                check(len(g)==20,'wrong timing count')
                name=('2k' if enabled else 'base')+('_hot_' if hot else '_fresh_')+str(n)
                summary[name]={k:[float(v) for v in np.percentile([r[k] for r in g],[50,95])]
                               for k in ('total','text','denoise','decode')}
                print('duration',name,round(summary[name]['total'][0],1),round(summary[name]['total'][1],1),
                      'text',round(summary[name]['text'][0],1),flush=True)
    write(ROOT/('timings_'+arm+'.json'),dict(arm=arm,summary=summary,details=logs))
if __name__=='__main__':run(sys.argv[1])
