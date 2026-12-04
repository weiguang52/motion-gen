"""Issue7 opt-in probes. No upstream files/weights or production defaults changed."""
import os
import torch
import torch.nn.functional as F

BUCKETS=(64,128,256,360)
def bucket_for(n):
    if not 20<=n<=360:raise ValueError('Unsupported frame count')
    return next(b for b in BUCKETS if b>=n)

def integrate_ab2(fn,y0,t,**kwargs):
    """Uniform-grid explicit AB2 for the rectified-flow velocity, not DPM++ diffusion."""
    if len(t)<2:raise ValueError('Empty integration grid')
    dt=t[1:]-t[:-1]
    if not torch.allclose(dt,dt[:1].expand_as(dt)):raise ValueError('AB2 requires uniform times')
    y=y0;previous=None
    for i in range(len(t)-1):
        velocity=fn(t[i],y)
        y=y+dt[i]*(velocity if previous is None else 1.5*velocity-.5*previous)
        previous=velocity
    return torch.stack((y0,y))

def install_fp16_linear_attention(network):
    """Only block Linear+SDPA FP16. Norm/RoPE/AdaLN/state stay FP32; cached FP16 weights."""
    names=[];scaled=os.getenv("HYMOTION_FP16_SCALE","0")=="1"
    for name,module in network.named_modules():
        if not name.startswith(('double_blocks.','single_blocks.')):continue
        if not isinstance(module,torch.nn.Linear):continue
        if any(part in name.split('.') for part in ('motion_mod','text_mod','modulation')):continue
        weight=module.weight.detach().half();bias=module.bias.detach() if module.bias is not None else None
        def forward(x,weight=weight,bias=bias):
            if scaled:
                scale=x.abs().amax(dim=-1,keepdim=True).clamp_min(1e-6)
                out=F.linear((x/scale).half(),weight,None).float()*scale
                return out if bias is None else out+bias.float()
            return F.linear(x.half(),weight,None if bias is None else bias.half()).float()
        module.forward=forward;names.append(name)
    import hymotion.network.hymotion_mmdit as mm
    original=mm.attention
    def attention(q,k,v,**kwargs):
        out=original(q.half(),k.half(),v.half(),**kwargs)
        return out.float()
    mm.attention=attention
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
    return names

class Experiments:
    def __init__(self,pipeline):
        self.pipeline=pipeline;self.network=pipeline.motion_transformer
        self.trim=os.getenv('HYMOTION_TRIM','off')
        self.precision=os.getenv('HYMOTION_PRECISION','strict')
        self.solver=os.getenv('HYMOTION_SOLVER','euler')
        self.cfg_tail=int(os.getenv('HYMOTION_CFG_TAIL','0'))
        if self.trim not in ('off','naive','preserve'):raise ValueError('Invalid trim mode')
        if self.precision not in ('strict','tf32','linear_fp16'):raise ValueError('Invalid precision')
        if self.solver not in ('euler','ab2') or not 0<=self.cfg_tail<=4:raise ValueError('Invalid sampler')
        self.linear_names=install_fp16_linear_attention(self.network) if self.precision=='linear_fp16' else []
        if self.solver=='ab2':
            import hymotion.pipeline.motion_diffusion as md
            md.odeint=integrate_ab2
        self.ropes=[];seen=set()
        for module in self.network.modules():
            rope=getattr(module,'rotary_emb',None)
            if rope is not None and id(rope) not in seen:
                seen.add(id(rope));self.ropes.append((rope,rope.freqs_cis))
        self.frames=360;self.bucket=360;self.calls=0;self.evaluated_branches=0
    def prepare(self,n,steps):
        if self.cfg_tail>=steps:raise ValueError('CFG tail must be less than steps')
        self.frames=n;self.steps=steps;self.bucket=bucket_for(n) if self.trim!='off' else 360
        self.calls=0;self.evaluated_branches=0
        gap=360-self.bucket;motion_len=self.bucket+int(self.network.insert_start_token)
        for rope,full in self.ropes:
            def sliced(table):return torch.cat((table[:motion_len],table[motion_len+gap:]),0)
            rope.freqs_cis=(tuple(sliced(t) for t in full) if isinstance(full,tuple) else sliced(full)) if gap and self.trim=='preserve' else full
    def forward(self,compute,*args,**kwargs):
        if args:raise ValueError('Probe requires keyword-only network call')
        self.calls+=1;kw=dict(kwargs);original_len=kw['x'].shape[1]
        if self.trim!='off':
            kw['x']=kw['x'][:,:self.bucket];kw['x_mask_temporal']=kw['x_mask_temporal'][:,:self.bucket]
        conditional_only=self.cfg_tail>0 and self.calls>self.steps-self.cfg_tail and kw['x'].shape[0]==2
        if conditional_only:kw={k:(v[1:] if isinstance(v,torch.Tensor) and v.ndim and v.shape[0]==2 else v) for k,v in kw.items()}
        self.evaluated_branches+=kw['x'].shape[0]
        old=torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32=self.precision=='tf32'
        try:result=compute(**kw)
        finally:torch.backends.cuda.matmul.allow_tf32=old
        if conditional_only:result=torch.cat((result,result),0)
        if result.shape[1]!=original_len:result=F.pad(result,(0,0,0,original_len-result.shape[1]))
        return result.float()
    def metadata(self):return dict(experimental_trim=self.trim,compute_frames=self.bucket,experimental_precision=self.precision,experimental_solver=self.solver,cfg_tail=self.cfg_tail,evaluated_branches=self.evaluated_branches,fp16_linear_count=len(self.linear_names))
