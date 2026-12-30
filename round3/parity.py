"""Secondary controls. Check native schedules on a fixed no-prefix batch and verify masked HY padding."""
from unittest.mock import patch
import sys,torch,numpy as np
from round1.codec import decode201,decode272,check
from round3.protocol import ROOT,plan,write
from round3.sample import Runner,rng,validate_frozen
from round3.metrics import geodesic

def diag(x,y,arm,rest):
    x,y=x.cpu().numpy(),y.cpu().numpy()
    dec=decode272 if arm=='v2' else decode201
    xyz=[];ang=[]
    for u,v in zip(x,y):
        a=dec(u,rest); b=dec(v,rest)
        xyz.extend(np.linalg.norm(a['joints']-b['joints'],axis=-1).ravel()*1000)
        ang.extend(geodesic(a['pose_mats'],b['pose_mats']).ravel())
    return dict(max_feature=float(abs(x-y).max()),fk_mean_mm=float(np.mean(xyz)),fk_max_mm=float(np.max(xyz)),deg_mean=float(np.mean(ang)))

@torch.no_grad()
def test(arm):
    check(arm in ('hy','v2'),'unknown backend')
    torch.manual_seed(20261212)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    check(torch.cuda.device_count()==1,'single offline GPU')
    rows,past=plan()
    validate_frozen(rows)
    rest=past['P01']['rest_joints']
    index={r['case_id']:r for r in rows}
    with np.load(ROOT/'predictions'/arm/'pack_060.npz',allow_pickle=False) as z:
        rr=[index[i] for i in z['ids']]
        saved=z['base']
    b=Runner(arm,rows)
    n=90; size=len(rr)
    check(size==10 and all(not r['prefix_id'] and r['future_frames']==n for r in rr),'control batch')
    y=b.draw(rr,past,0,n,False)
    m={'saved':diag(y,torch.as_tensor(saved,device='cuda'),arm,rest)}
    check(m['saved']['max_feature']<1e-4,'repeat')
    seeds=[rng(r['seed']) for r in rr]
    def normal():
        return torch.stack([torch.randn(n,b.d,generator=g,device='cuda') for g in seeds])
    x0=normal()
    # Classifier-free guidance and the original sampler with identical random tensors.
    if arm=='v2':
        from model.cfg_sampler import ClassifierFreeSampleModel
        model=ClassifierFreeSampleModel(b.b.model).eval()
        x=x0.transpose(1,2).unsqueeze(2)
        live=b.b.model.encode_text([r['prompt'] for r in rr])
        kwargs={'y':{'text_embed':live,'mask':torch.ones((size,1,1,n),device='cuda',dtype=torch.bool),
                 'lengths':torch.full((size,),n,device='cuda',dtype=torch.long),
                 'scale':torch.full((size,),2.5,device='cuda')}}
        val,ctx,mask=b.embeddings(rr)
        m['embedding_diff']=[float(abs(live['vtxt'].transpose(0,1)-val[size:]).max()),
                      float(abs(live['ctxt'].transpose(0,1)[:,:ctx.size(1)]-ctx[size:]).masked_fill(~mask[size:,:,None],0.).max())]
        fixed=[]
        def noise_like(a,*args,**kw):
            check(a.shape==x.shape,'noise shape')
            fixed.append(1)
            return normal().transpose(1,2).unsqueeze(2)
        with b.b.precision(),patch.object(torch,'randn_like',new=noise_like):
            s=b.b.diffusion.logsnr_sample_loop(model,tuple(x.shape),steps=50,noise=x,clip_denoised=False,
                 model_kwargs=kwargs,device='cuda',progress=False)
        check(len(fixed)==50,'wrong NFE')
        sample=s.squeeze(2).transpose(1,2)
        m['nfe']=len(fixed)
    else:
        from torchdiffeq import odeint
        emb=b.embeddings(rr)
        def evolve(x):
            valid=torch.arange(x.size(1),device='cuda')[None].expand(2*size,-1)<n
            def f(t,x):
                g,c,mask=emb
                output=b.b.model(x=torch.cat([x,x]),ctxt_input=c,vtxt_input=g,
                     timesteps=t.expand(2*size),x_mask_temporal=valid,ctxt_mask_temporal=mask)
                a,q=output.chunk(2,dim=0)
                return a+5.*(q-a)
            return odeint(f,x,torch.linspace(0,1,17,device='cuda'),method='euler')[-1][:,:n]
        sample=evolve(torch.nn.functional.pad(x0,(0,0,0,360-n)))
        m['nfe']=16
        full=torch.cat((x0,torch.randn(size,360-n,b.d,device='cuda')),dim=1)
        m['random_pad']=diag(y,evolve(full)*b.std+b.mu,arm,rest)
    m['native']=diag(y,sample*b.std+b.mu,arm,rest)
    print('NATIVE',arm,m,flush=True)

    check(m['native']['fk_mean_mm'] < .35, 'sampler mismatch')
    if arm=='hy':check(m['random_pad']['fk_mean_mm'] < .35,'invalid pads affect active frames')
    write(ROOT/('native_'+arm+'.json'),m)
    b.ad.remove()
    print('NATIVE_PARITY_OK',arm,flush=True)
if __name__=='__main__':test(sys.argv[1])
