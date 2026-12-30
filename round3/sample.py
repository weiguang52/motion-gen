"""Padded HY, native-length 272. Only the observed 20 frames may be replaced."""
import argparse, contextlib, os, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from round1.adapter import GROUPS
from .control import Controlled, condition
from .intent import route, policy_index
from round1.backends import Backend
from round1.codec import check, sha256
from .train import restore
from .protocol import ROOT, TRAIN, DATA, PACK, HYPER, plan, bins, write, load_json

def rng(seed):
    return torch.Generator(device='cuda').manual_seed(seed)
def dup(x):
    return torch.cat((x,x),0)

class Runner:
    def __init__(self,arm,rows):
        self.arm=arm
        self.opt=HYPER[arm]
        weights=Path(os.environ['HYC' if arm=='hy' else 'SB'])
        self.prompts=list(dict.fromkeys(r['prompt'] for r in rows))
        self.b=Backend(SimpleNamespace(arm=arm,dataset=DATA,weights=weights),
                       [{'text':p} for p in self.prompts])
        self.ad=Controlled(self.b.model,arm,32).cuda().eval()
        path=TRAIN/(arm+'-pilot')/'adapter_2000.npz'
        self.delta=sha256(path)
        self.manifest=load_json(TRAIN/(arm+'-pilot')/'verified.json')
        check(self.delta==self.manifest['checkpoints']['2000'] and self.manifest['reload_exact']
              and self.manifest['pack_sha256']==sha256(PACK/'round3.json')
              and self.manifest['checkpoint_sha256']==self.b.checkpoint,'wrong delta or parent')
        restore(path,self.ad)
        files=[self.b.stats/f for f in ('Mean.npy','Std.npy')]
        check([sha256(p) for p in files]==self.manifest['mean_std_sha256'],'changed normalization')
        self.mu,self.std=[torch.tensor(np.load(p,allow_pickle=False).reshape(-1),
                                  device='cuda',dtype=torch.float32) for p in files]
        self.d=len(self.std)
        self.keep=self.std>=(.001 if arm=='hy' else 1.e-8)
        self.std=torch.where(self.keep,self.std,0.)
        if arm=='hy':
            params=torch.load(weights/'latest.ckpt',map_location='cpu',mmap=True,weights_only=True)['model_state_dict']
            self.null=[params[k].float().cuda() for k in ('null_vtxt_feat','null_ctxt_input')]
            self.grid=torch.linspace(0,1,self.opt['steps']+1,device='cuda')
        else:
            from diffusion.respace import SpacedDiffusion
            from diffusion.spacing import build_spaced_timesteps
            m=self.b.diffusion
            t=build_spaced_timesteps(m.num_timesteps,self.opt['steps'],spacing='logsnr',betas=m.betas)
            self.dd=SpacedDiffusion(use_timesteps=t,betas=m.betas,model_mean_type=m.model_mean_type,
               model_var_type=m.model_var_type,loss_type=m.loss_type,rescale_timesteps=False,data_rep=m.data_rep)
            check(len(self.dd.timestep_map)==self.opt['steps'] and m.model_var_type.name=='FIXED_SMALL'
                  and m.model_mean_type.name=='START_X','unexpected DDPM')
            self.grid=torch.tensor(self.dd.timestep_map,device='cuda')
            self.dd_coeff=[torch.tensor(x,dtype=torch.float32,device='cuda') for x in
                (self.dd.sqrt_alphas_cumprod,self.dd.sqrt_one_minus_alphas_cumprod,
                 self.dd.posterior_mean_coef1,self.dd.posterior_mean_coef2,
                 self.dd.posterior_log_variance_clipped)]
            check(np.allclose(m.alphas_cumprod[self.dd.timestep_map],self.dd.alphas_cumprod,rtol=1e-6),'wrong levels')
    def embeddings(self,rows):
        g,c,m=self.b.embeddings([self.prompts.index(r['prompt']) for r in rows])
        g,c=g.float(),c.float()
        if self.arm=='v2':
            # Exactly mdm.mask_cond(..., force_mask=True) before projection.
            u,v=torch.zeros_like(g),torch.zeros_like(c)
        else:
            u,v=(a.expand_as(b) for a,b in zip(self.null,(g,c)))
        return torch.cat((u,g)),torch.cat((v,c)),dup(m)
    def draw(self,rows,past,h,n,enabled,emb=None,*,skip=True):
        b=len(rows)
        d=self.d
        seeds=sorted({r['seed'] for r in rows})
        it=[seeds.index(r['seed']) for r in rows]
        ix=torch.tensor(it,device='cuda')
        gs=[rng(s) for s in seeds]
        # Fresh per-seed sequence. Only a given seed controls future initial/step noise.
        def noise():
            return torch.stack([torch.randn(n,d,generator=g,device='cuda') for g in gs])[ix]
        width=360 if self.arm=='hy' else n+h
        check(n+h<=width and h in (0,20),'unsupported interval')
        x=torch.nn.functional.pad(noise(),(0,0,0,width-n-h))
        valid=torch.arange(width,device='cuda')[None].expand(b,-1)<h+n
        length=torch.full((b,),h,dtype=torch.long,device='cuda')
        groups=torch.ones((b,width,len(GROUPS)),dtype=torch.bool,device='cuda')
        clean=torch.zeros((b,width,d),device='cuda')
        state=torch.zeros((b,3),device='cuda')
        intents=[]
        if h:
            source=np.stack([past[r['prefix_id']][self.arm] for r in rows])
            original=torch.as_tensor(source,dtype=torch.float32,device='cuda')
            clean[:,:h]=torch.where(self.keep,(original-self.mu)/self.std.clamp_min(1.e-12),0.)
        policy=torch.zeros_like(state)
        for i,row in enumerate(rows):
            seated=False
            if h:
                j=past[row['prefix_id']]['joints'][-1]
                hip=j[0,1]
                dh=hip-j[[7,8,10,11],1].min()
                seated=bool(dh<.275 and j[15,1]-hip>.265 and j[[4,5],1].min()-hip>-.18)
                state[i,2 if seated else (1 if dh>.65 else 0)]=1.
            intent=route(row['prompt'],seated=seated)
            intents.append(intent)
            policy[i,policy_index(intent)]=1.
        if emb is None:emb=self.embeddings(rows)
        _,ctx,missing,_=condition(clean,clean,valid,groups,length,state,policy)
        if enabled and skip and h:
            use_std=torch.where(self.keep,self.std,1.)
            ref=self.ad.reference(ctx,length,torch.tensor(intents,device='cuda'),state,groups,self.mu,use_std)
            ref=ref[0],ref[1][:,h:]
        cond=self.ad.enabled(dup(ctx),dup(missing)) if enabled else contextlib.nullcontext()
        valid2=dup(valid)
        steps=self.opt['steps']
        cfg=self.opt['cfg']
        with cond,self.b.precision():
            for t in (range(steps) if self.arm=='hy' else reversed(range(steps))):
                level=self.grid[t]
                xt=torch.cat((clean[:,:h],x),dim=1) if h else x
                un,con=self.b.predict(dup(xt),level.expand(2*b),valid2,emb)[:,h:].float().chunk(2)
                pred=un+cfg*(con-un)
                if enabled and skip and h:
                    pred=self.ad.correct(pred,x,level.expand(b),ref)
                if self.arm=='hy':
                    x=x+(self.grid[t+1]-level)*pred
                else:
                    a,beta,logvar=self.dd_coeff[2:]
                    x=a[t]*pred+beta[t]*x
                    if t:
                        x=x+torch.exp(.5*logvar[t])*noise()
        x=x[:,:n]*self.std+self.mu
        check(torch.isfinite(x).all().item(),'nonfinite raw output')
        return torch.cat((original,x),dim=1) if h else x

def validate_frozen(rows):
    path=ROOT/'frozen_eval/protocol.json'
    spec=load_json(path)
    check(spec['rows']==rows and spec['hyper']==HYPER and spec['training_pack']==sha256(PACK/'round3.json')
          and all(sha256(Path(__file__).parent/k)==v for k,v in spec['sources'].items()),'evaluation drift')
    return sha256(path)

def run(arm,batch):
    check(torch.cuda.is_available() and torch.cuda.device_count()==1,'use one offline GPU')
    torch.manual_seed(20261212)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    rows,past=plan()
    digest=validate_frozen(rows)
    b=Runner(arm,rows)
    check(load_json(ROOT/'training_audit.json')['delta'][arm]==b.delta,'unpaired training')
    folder=ROOT/'predictions'/arm
    folder.mkdir(exist_ok=True,parents=True)
    meta=dict(model=arm,precision='fp32',mode=HYPER[arm],manifest=digest,checkpoint=b.b.checkpoint,
              adapter=b.delta,batch=batch,device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    if not (folder/'config.json').exists():write(folder/'config.json',meta)
    check(load_json(folder/'config.json')==meta,'unexpected prior outputs')
    print('sampling',arm,batch,flush=True)
    t0=time.monotonic()
    hashes={}
    count=0
    with torch.no_grad():
        for i,(h,n,rr) in enumerate(bins(rows,batch)):
            path=folder/f'pack_{i:03d}.npz'
            ids=[r['case_id'] for r in rr]
            if not path.exists():
                pair={}
                for key,enabled in [('base',False),('adapt',True)]:
                    z=b.draw(rr,past,h,n,enabled)
                    pair[key]=z.cpu().numpy()
                    if i==0:
                        replay=b.draw(rr,past,h,n,enabled)
                        err=(z-replay).abs().amax().item()
                        print('determinism',arm,key,err,flush=True)
                        check(err<1.e-4,'nondeterministic')
                temp=path.with_suffix('.partial')
                with temp.open('wb') as f:np.savez(f,ids=np.array(ids),**pair)
                os.replace(temp,path)
            with np.load(path,allow_pickle=False) as f:
                check(f['ids'].tolist()==ids,'unexpected case order')
                a,c=f['base'],f['adapt']
                check(a.shape==c.shape==(len(rr),n+h,b.d) and np.isfinite(a).all() and
                      np.isfinite(c).all() and not np.array_equal(a,c),'output verification')
                if h:
                    source=np.stack([past[r['prefix_id']][arm] for r in rr])
                    check(np.array_equal(a[:,:h],source) and np.array_equal(c[:,:h],source),'changed prefix')
            hashes[path.name]=sha256(path)
            count+=len(rr)
            if i%5==0 or count in (600,760):
                print(arm,count,round(time.monotonic()-t0,1),'s',round(torch.cuda.max_memory_allocated()/2**30,2),'GiB',flush=True)
    b.ad.remove()
    check(count==len(rows),'missing cases')
    write(folder/'complete.json',dict(**meta,files=hashes,per_model=count,elapsed=time.monotonic()-t0))
    print('COMPLETE',count,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=['hy','v2'])
    p.add_argument('--batch',type=int,default=10)
    a=p.parse_args()
    run(a.arm,a.batch)
