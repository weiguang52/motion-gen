"""Isolated, stateless HY-Motion Lite inference. No prompt rewrite/duration LLM."""
import contextlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from collections import OrderedDict
from hymotion_ipc import encode_packet
from hymotion_export import export_chunk, validate_checkpoint_keys
from hymotion_batching import install_mesh_batching


def emit(value):
    print(json.dumps(value,allow_nan=False),flush=True)


class Runtime:
    def __init__(self):
        started=time.perf_counter()
        import numpy as np
        import torch
        from hymotion_fastfloor import install_floor_minimum
        from hymotion_tuning import move_rotary_tables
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
        self.ipc=os.getenv('HYMOTION_IPC','npz')
        if self.ipc not in ('npz','json'):raise ValueError('HYMOTION_IPC must be npz or json')
        self.fast_floor=os.getenv('HYMOTION_FAST_FLOOR','1')=='1'
        original=self.pipeline.body_model.forward
        if self.fast_floor:install_floor_minimum(self.pipeline.body_model,self.mesh_batch_frames or 120)
        # Compare the real fixed rig before accepting traffic, not every request.
        gen=torch.Generator(device='cpu').manual_seed(1729)
        six=torch.randn((4,22,6),generator=gen).to(self.device)
        trans=torch.randn((4,3),generator=gen).to(self.device)
        with torch.no_grad():
            ref=original({'rot6d':six,'trans':trans})
            got=self.pipeline.body_model.forward({'rot6d':six,'trans':trans})
        floor_error=float((ref['vertices'][...,1].amin(1)-got['vertices'][...,1].amin(1)).abs().max())
        joints_error=float((ref['keypoints3d']-got['keypoints3d']).abs().max())
        probe=export_chunk(six.cpu().numpy(),trans.cpu().numpy(),self.rest,self.parents,'selftest',{},True)
        self.startup_fk_error=float(np.abs(probe['motion'].transpose(2,0,1)-(ref['keypoints3d'][:,:22]+trans[:,None]).cpu().numpy()).max())
        if floor_error>2e-6 or joints_error>1e-6 or self.startup_fk_error>1e-4:raise RuntimeError('Startup geometry selftest failed')
        self.startup_geometry=dict(floor_error_m=floor_error,joints_error_m=joints_error,fk_error_m=self.startup_fk_error)
        del ref,got,six,trans,probe
        self.cache_enabled=os.getenv('HYMOTION_TEXT_CACHE','1')=='1'
        self.cache_capacity=int(os.getenv('HYMOTION_TEXT_CACHE_ENTRIES','64'))
        if self.cache_capacity<1:raise ValueError('Text cache capacity must be positive')
        self.cache=OrderedDict()
        self.dtype=os.getenv('HYMOTION_DTYPE','fp32')
        if self.dtype not in ('fp32','bf16'):raise ValueError('HYMOTION_DTYPE must be fp32 or bf16')
        self.compiled=os.getenv('HYMOTION_TORCH_COMPILE','0')=='1'
        network=self.pipeline.motion_transformer
        if self.dtype=='bf16':network.to(dtype=torch.bfloat16)
        self.rope_cache=os.getenv('HYMOTION_ROPE_DEVICE_CACHE','1')=='1'
        self.rope_tables_moved=move_rotary_tables(network,self.device) if self.rope_cache else 0
        from hymotion_experiments import Experiments
        self.experiments=Experiments(self.pipeline)
        self.gpu_post=os.getenv("HYMOTION_GPU_POST","1")=="1"
        if self.gpu_post:
            from hymotion_gpu_post import install_gpu_smoothing
            install_gpu_smoothing(self.pipeline)
        self.stage_times={}
        original_decode=self.pipeline.decode_motion_from_latent
        def timed_decode(*args,**kwargs):
            torch.cuda.synchronize(self.device);tick=time.perf_counter()
            self.stage_times["inference_s"]=tick-self.sample_started
            result=original_decode(*args,**kwargs)
            torch.cuda.synchronize(self.device);self.stage_times["postprocess_s"]=time.perf_counter()-tick
            return result
        if os.getenv("HYMOTION_PROFILE","0")=="1":self.pipeline.decode_motion_from_latent=timed_decode
        original_forward=network.forward
        def precision_forward(*args,**kwargs):
            with torch.autocast('cuda',dtype=torch.bfloat16,enabled=self.dtype=='bf16'):
                return original_forward(*args,**kwargs)
        compute=torch.compile(precision_forward,mode=os.getenv('HYMOTION_COMPILE_MODE','reduce-overhead')) if self.compiled else precision_forward
        self.forward_calls=0
        def counted(*args,**kwargs):
            self.forward_calls+=1
            return self.experiments.forward(compute,*args,**kwargs)
        network.forward=counted
        self.compile_warmup_s=0.
        if self.compiled:
            warm=time.perf_counter()
            with torch.inference_mode():
                hidden=self.pipeline.encode_text({'text':['A person stands still.']})
                self.pipeline.validation_steps=16
                self.profiled_cuda_graph_launches=None
                for frames in (60,120,240,360) if self.experiments.trim!="off" else (60,360):
                    self.experiments.prepare(frames,16)
                    self.sample_started=time.perf_counter()
                    torch.compiler.cudagraph_mark_step_begin()
                    if frames==360 and os.getenv('HYMOTION_COMPILE_PROFILE','1')=='1':
                        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profile:
                            self.pipeline.generate('A person stands still.',[999],frames/30,cfg_scale=5.,hidden_state_dict=hidden,length=frames)
                        self.profiled_cuda_graph_launches=sum('cudagraphlaunch' in event.name.lower() for event in profile.events())
                    else:
                        self.pipeline.generate('A person stands still.',[999],frames/30,cfg_scale=5.,hidden_state_dict=hidden,length=frames)
            torch.cuda.synchronize(self.device);self.compile_warmup_s=time.perf_counter()-warm
        self.compile_metrics={}
        if self.compiled:
            from torch._dynamo.utils import counters
            import torch._inductor.metrics as metrics
            self.compile_metrics=dict(unique_graphs=int(counters['stats']['unique_graphs']),generated_kernels=int(metrics.generated_kernel_count),profiled_cuda_graph_launches=self.profiled_cuda_graph_launches)
        self.startup_s=time.perf_counter()-started

    def generate(self,request):
        t=self.torch
        text=request['text'];n=request['num_frames'];steps=request.get('sampling_steps') or int(os.getenv('HYMOTION_DEFAULT_STEPS','16'));seed=request.get('seed') or 0;cfg=request.get('guidance_scale') or 5.
        if not 20<=n<=360 or not 1<=steps<=100:raise ValueError('HY duration/steps outside supported bounds')
        t.cuda.synchronize(self.device);start=time.perf_counter()
        hit=self.cache_enabled and text in self.cache
        if hit:
            hidden=self.cache.pop(text);self.cache[text]=hidden
        else:
            hidden=self.pipeline.encode_text({'text':[text]})
            if self.cache_enabled:
                self.cache[text]=hidden
                if len(self.cache)>self.cache_capacity:self.cache.popitem(last=False)
        t.cuda.synchronize(self.device);encoded=time.perf_counter()
        self.pipeline.validation_steps=steps
        self.forward_calls=0
        self.experiments.prepare(n,steps)
        if self.compiled:t.compiler.cudagraph_mark_step_begin()
        self.sample_started=time.perf_counter()
        output=self.pipeline.generate(text,[seed],n/30,cfg_scale=cfg,hidden_state_dict=hidden,length=n)
        if self.forward_calls!=steps:raise RuntimeError('Sampler model-call count mismatch')
        t.cuda.synchronize(self.device);generated=time.perf_counter()
        rot6d=output['rot6d'][0].numpy();translation=output['transl'][0].numpy()
        if len(rot6d)!=n:raise RuntimeError('HY returned unexpected frame count')
        meta=dict(sampling_steps=steps,model_forward_calls=self.forward_calls,seed=seed,guidance_scale=cfg,num_seeds=1,mesh_batch_frames=self.mesh_batch_frames,disable_rewrite=True,disable_duration_est=True,text_cache_hit=hit,text_cache_enabled=self.cache_enabled,text_encode_s=encoded-start,generate_decode_s=generated-encoded,aits_model_s=generated-start,native_rotation_joints=int(rot6d.shape[1]),predicted_finger_motion=False,postprocessing='upstream SLERP sigma1 + Savitzky-Golay11/poly5; one clip-global mesh-floor offset')
        meta.update(self.stage_times)
        meta.update(self.experiments.metadata())
        meta["experimental_gpu_post"]=self.gpu_post
        meta.update(dtype=self.dtype,torch_compile=self.compiled,compile_warmup_s=self.compile_warmup_s,
                    fast_floor=self.fast_floor,ipc=self.ipc,rope_device_cache=self.rope_cache,rope_tables_moved=self.rope_tables_moved,compile_metrics=self.compile_metrics,fk_validation='startup',
                    fk_reference_max_abs_m=self.startup_fk_error)
        geometry=None
        if self.gpu_post:
            from hymotion_gpu_post import export_geometry
            geometry=export_geometry(rot6d,translation,self.rest,self.parents,self.device)
        chunk=export_chunk(rot6d,translation,self.rest,self.parents,text,meta,as_arrays=self.ipc=='npz',precomputed_geometry=geometry)
        meta['export_s']=time.perf_counter()-generated
        meta['worker_total_s']=time.perf_counter()-start
        chunk['native_rot6d']=rot6d if self.ipc=='npz' else rot6d.tolist()
        chunk['source_metadata']=dict(skeleton='official HY fixed 52-joint SMPL-H-order rig; first22 exported',parents=self.parents[:22].tolist(),rest_joints=self.rest[:22].tolist(),rotation_6d_convention='first two columns interleaved',no_rewrite=True,continuation_supported=False)
        return chunk


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):runtime=Runtime()
        emit(dict(ready=True,fps=30,streaming_mode='whole_sequence',startup_s=runtime.startup_s,ipc=runtime.ipc,startup_geometry=runtime.startup_geometry))
    except Exception:
        traceback.print_exc(file=sys.stderr);emit(dict(error='HY-Motion initialization failed; see worker log'));return
    for line in sys.stdin:
        try:
            command=json.loads(line)
            if command['op']!='generate':raise ValueError('HY supports stateless generate only')
            with contextlib.redirect_stdout(sys.stderr),runtime.torch.inference_mode():result=runtime.generate(command['request'])
            if runtime.ipc=='npz':
                data=encode_packet(result)
                sys.stdout.buffer.write(json.dumps({'npz_bytes':len(data)}).encode()+b'\n'+data);sys.stdout.buffer.flush()
            else:emit(result)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr);emit(dict(error=str(exc)))

if __name__=='__main__':main()
