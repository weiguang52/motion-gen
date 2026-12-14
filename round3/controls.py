"""Supplementary controls, independent of frozen main scores."""
from collections import Counter
import sys,time,numpy as np,torch
from round1.codec import decode201,decode272,check
from round3.protocol import ROOT,plan,load_json,bins
from .secondary import write
from round3.sample import Runner,validate_frozen
from round3.metrics import measure
def run(arm):
    check(arm in ('hy','v2'),'unknown backend')
    torch.manual_seed(20261212)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows,past=plan()
    digest=validate_frozen(rows)
    check(torch.cuda.device_count()==1,'require offline gpu only')
    exp=[r for r in rows if r['condition']=='express']
    check(len(exp)==200 and all(r['prompt'].startswith('A person ') for r in exp),'expression list')
    extras=[dict(r,prompt='A person stays seated on the floor and '+r['prompt'][9:]) for r in exp]
    full=[r for r in rows if r['prefix_id']]
    b=Runner(arm,rows+extras)
    check(load_json(ROOT/'training_audit.json')['delta'][arm]==b.delta,'delta')
    res={}
    t=time.monotonic()
    for tag,subset,enabled,skip in [('no_skip',full,True,False),('explicit',extras,True,True),
                                    ('base_explicit',extras,False,False)]:
        out={}
        with torch.no_grad():
            for i,(h,n,rr) in enumerate(bins(subset,10)):
                xx=b.draw(rr,past,h,n,enabled,skip=skip).cpu().numpy()
                for r,x in zip(rr,xx):
                    hist=past[r['prefix_id']]
                    check(np.array_equal(x[:h],hist[arm]),'changed prefix')
                    c=decode201(x,hist['rest_joints']) if arm=='hy' else decode272(x,hist['rest_joints'],hist)
                    out[r['case_id']]=measure(c,r)
                if i%15==0:print(tag,len(out),round(time.monotonic()-t,1),flush=True)
        check(len(out)==len(subset),'missing secondary cases')
        res[tag]=out
        print(tag,Counter(r['condition'] for r in subset if out[r['case_id']]['continuous_success']),flush=True)
    b.ad.remove()
    write(ROOT/('controls_'+arm+'.json'),dict(protocol=digest,checkpoint=b.delta,results=res))
    print('CONTROLS_OK',arm,flush=True)
if __name__=='__main__':run(sys.argv[1])
