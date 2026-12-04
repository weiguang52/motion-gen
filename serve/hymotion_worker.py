"""Isolated, stateless HY-Motion Lite inference. No prompt rewrite/duration LLM."""
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from hymotion_export import export_chunk, validate_checkpoint_keys
from hymotion_batching import install_mesh_batching


def emit(value):
    print(json.dumps(value,allow_nan=False),flush=True)


class Runtime:
    def __init__(self):
        started=time.perf_counter()
        import numpy as np
        import torch
        import yaml
        from hymotion.utils.loaders import load_object
        self.np,self.torch=np,torch
        torch.set_num_threads(int(os.getenv('HYMOTION_CPU_THREADS','4')))
        self.device=torch.device(os.getenv('HYMOTION_DEVICE','cuda:1'))
        model=Path(os.environ['HYMOTION_MODEL_DIR'])
        config=yaml.safe_load((model/'config.yml').read_text())
        self.pipeline=load_object(config['train_pipeline'],config['train_pipeline_args'],network_module=config['network_module'],network_module_args=config['network_module_args'])
        # Do not permit the upstream missing-checkpoint/random-weight fallback.
        checkpoint=model/'latest.ckpt'
        if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
        weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
        incompatible=self.pipeline.load_state_dict(weights['model_state_dict'],strict=False)
        validate_checkpoint_keys(incompatible.missing_keys,incompatible.unexpected_keys)
        self.external_rig_buffers=incompatible.missing_keys
        del weights
        self.pipeline.eval().requires_grad_(False).to(self.device)
        self.pipeline.text_encoder=load_object(self.pipeline._text_encoder_module,self.pipeline._text_encoder_cfg)
        self.pipeline.text_encoder.eval().requires_grad_(False).to(self.device)
        self.mesh_batch_frames=int(os.getenv('HYMOTION_MESH_BATCH_FRAMES','120'))
        install_mesh_batching(self.pipeline.body_model,self.mesh_batch_frames)
        self.rest=self.pipeline.body_model.j_template.detach().cpu().numpy()
        self.parents=self.pipeline.body_model.parents.detach().cpu().numpy()
        self.cache_enabled=os.getenv('HYMOTION_TEXT_CACHE','0')=='1'
        self.cache={}
        self.startup_s=time.perf_counter()-started

    def generate(self,request):
        t=self.torch
        text=request['text'];n=request['num_frames'];steps=request.get('sampling_steps') or int(os.getenv('HYMOTION_DEFAULT_STEPS','16'));seed=request.get('seed') or 0;cfg=request.get('guidance_scale') or 5.
        if not 20<=n<=360 or not 1<=steps<=100:raise ValueError('HY duration/steps outside supported bounds')
        t.cuda.synchronize(self.device);start=time.perf_counter()
        hit=self.cache_enabled and text in self.cache
        if hit:
            hidden=self.cache[text]
        else:
            hidden=self.pipeline.encode_text({'text':[text]})
            if self.cache_enabled:
                self.cache[text]=hidden
                if len(self.cache)>32:self.cache.pop(next(iter(self.cache)))
        t.cuda.synchronize(self.device);encoded=time.perf_counter()
        self.pipeline.validation_steps=steps
        calls=[0]
        def counted(*_): calls[0]+=1
        hook=self.pipeline.motion_transformer.register_forward_hook(counted)
        try:
            output=self.pipeline.generate(text,[seed],n/30,cfg_scale=cfg,hidden_state_dict=hidden,length=n)
        finally:
            hook.remove()
        if calls[0]!=steps:raise RuntimeError('Euler model-call count mismatch')
        t.cuda.synchronize(self.device);generated=time.perf_counter()
        rot6d=output['rot6d'][0].numpy();translation=output['transl'][0].numpy()
        if len(rot6d)!=n:raise RuntimeError('HY returned unexpected frame count')
        meta=dict(sampling_steps=steps,model_forward_calls=calls[0],seed=seed,guidance_scale=cfg,num_seeds=1,mesh_batch_frames=self.mesh_batch_frames,disable_rewrite=True,disable_duration_est=True,text_cache_hit=hit,text_cache_enabled=self.cache_enabled,text_encode_s=encoded-start,generate_decode_s=generated-encoded,aits_model_s=generated-start,native_rotation_joints=int(rot6d.shape[1]),predicted_finger_motion=False,postprocessing='upstream SLERP sigma1 + Savitzky-Golay11/poly5; one clip-global mesh-floor offset')
        chunk=export_chunk(rot6d,translation,self.rest,self.parents,text,meta)
        # Check FK against upstream fixed-rig LBS; global translation added once.
        with t.no_grad():
            reference=self.pipeline.body_model.forward({'rot6d':output['rot6d'][0].to(self.device),'trans':output['transl'][0].to(self.device)})['keypoints3d'][:,:22].cpu().numpy()+translation[:,None,:]
        xyz=self.np.asarray(chunk['motion']).transpose(2,0,1)
        error=float(self.np.max(self.np.abs(xyz-reference)))
        if error>1e-4:raise RuntimeError('FK mismatch '+str(error))
        meta['fk_reference_max_abs_m']=error
        meta['worker_total_s']=time.perf_counter()-start
        chunk['native_rot6d']=rot6d.tolist()
        chunk['source_metadata']=dict(skeleton='official HY fixed 52-joint SMPL-H-order rig; first22 exported',parents=self.parents[:22].tolist(),rest_joints=self.rest[:22].tolist(),rotation_6d_convention='first two columns interleaved',no_rewrite=True,continuation_supported=False)
        return chunk


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):runtime=Runtime()
        emit(dict(ready=True,fps=30,streaming_mode='whole_sequence',startup_s=runtime.startup_s))
    except Exception:
        traceback.print_exc(file=sys.stderr);emit(dict(error='HY-Motion initialization failed; see worker log'));return
    for line in sys.stdin:
        try:
            command=json.loads(line)
            if command['op']!='generate':raise ValueError('HY supports stateless generate only')
            with contextlib.redirect_stdout(sys.stderr),runtime.torch.inference_mode():result=runtime.generate(command['request'])
            emit(result)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr);emit(dict(error=str(exc)))

if __name__=='__main__':main()
