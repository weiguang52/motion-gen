"""Pinned-local TACD inference; no downloads or prompt rewriting in the worker."""
import contextlib,json,os,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from serve.tacd_export import export_tacd


def emit(obj):print(json.dumps(obj,allow_nan=False),flush=True)


class Runtime:
    def __init__(self):
        start=time.perf_counter()
        import torch
        from transformers import AutoModel
        self.t=torch
        torch.set_num_threads(int(os.getenv('TACD_CPU_THREADS','4')))
        self.device=torch.device(os.getenv('TACD_DEVICE','cuda:0'))
        model_dir=os.environ['TACD_MODEL_DIR']
        self.model,info=AutoModel.from_pretrained(model_dir,trust_remote_code=True,
            local_files_only=True,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,
            output_loading_info=True)
        if any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs')):
            raise RuntimeError('TACD checkpoint/config mismatch: '+str(info))
        self.model.eval().requires_grad_(False).to(self.device)
        self.model.load_text_encoders(device=self.device,llm_path=os.environ['TACD_LLM_DIR'],
            clip_path=os.environ['TACD_CLIP_DIR'],local_files_only=True)
        if self.model.config.fps!=30 or self.model.config.num_inference_steps!=8:
            raise ValueError('Expected official 30fps/8step TACD config')
        self.startup_s=time.perf_counter()-start

    def generate(self,req):
        t=self.t;n=req['num_frames'];seed=req.get('seed') or 0;steps=req.get('sampling_steps') or 8
        if steps!=8 or not 20<=n<=360:raise ValueError('TACD supports 8 steps, 20..360 frames')
        cfg=req.get('guidance_scale') or 5.
        t.cuda.synchronize(self.device);start=time.perf_counter()
        times={};calls=[0]
        def counted(*args):calls[0]+=1
        hook=self.model.transformer.register_forward_hook(counted)
        original=self.model.encode_text
        def timed(prompts):
            result=original(prompts);t.cuda.synchronize(self.device)
            times['encoded']=time.perf_counter();return result
        self.model.encode_text=timed
        try:
            out=self.model.generate([req['text']],num_frames=n,seed=seed,
                                    num_inference_steps=8,guidance_scale=cfg)
        finally:
            self.model.encode_text=original;hook.remove()
        t.cuda.synchronize(self.device);done=time.perf_counter()
        if calls[0]!=8 or out.joints.shape!=(1,n,22,3):raise ValueError('TACD calls/length mismatch')
        meta=dict(sampling_steps=8,model_forward_calls=calls[0],seed=seed,guidance_scale=cfg,
            distilled=True,dtype='bfloat16',num_seeds=1,text_cache_enabled=False,text_cache_hit=False,
            disable_rewrite=True,disable_duration_est=True,mesh_decode=False,
            text_encode_s=times['encoded']-start,generate_decode_s=done-times['encoded'],
            aits_model_s=done-start,postprocessing='official TACD no smoothing/no floor alignment')
        chunk=export_tacd(out.joints[0],out.rot6d[0],out.transl[0],self.model.config.joint_template,
                          self.model.config.parents,req['text'],meta)
        meta['worker_total_s']=time.perf_counter()-start
        return chunk


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):runtime=Runtime()
        emit(dict(ready=True,fps=30,startup_s=runtime.startup_s))
    except Exception:
        traceback.print_exc(file=sys.stderr);emit(dict(error='TACD initialization failed; see log'));return
    for line in sys.stdin:
        try:
            cmd=json.loads(line)
            if cmd['op']!='generate':raise ValueError('TACD supports stateless generation only')
            with contextlib.redirect_stdout(sys.stderr),runtime.t.inference_mode():
                chunk=runtime.generate(cmd['request'])
            emit(chunk)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr);emit(dict(error=str(exc)))

if __name__=='__main__':main()
