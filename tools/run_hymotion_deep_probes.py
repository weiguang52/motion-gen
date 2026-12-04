"""Issue7 serial probes, fixed 55 daily jobs. Never touches production port8018."""
import argparse,io,json,os,signal,socket,subprocess,time
from pathlib import Path
import numpy as np
import requests
from serve.benchmark_hymotion import PROMPTS
from serve.benchmark_hymotion_perf import differences
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/hymotion_deep_issue7_20261204'
TRIALS=[('baseline',{}),('strict_compile',{'HYMOTION_TORCH_COMPILE':'1'}),('trim_compile',{'HYMOTION_TRIM':'preserve','HYMOTION_TORCH_COMPILE':'1'}),('gpu_compile',{'HYMOTION_GPU_POST':'1','HYMOTION_TORCH_COMPILE':'1'}),('gpu_trim_compile',{'HYMOTION_GPU_POST':'1','HYMOTION_TRIM':'preserve','HYMOTION_TORCH_COMPILE':'1'}),('gpu_direct_compile',{'HYMOTION_GPU_POST':'1','HYMOTION_TORCH_COMPILE':'1','DIRECT':'1'}),('trim_naive',{'HYMOTION_TRIM':'naive'}),('trim_preserve',{'HYMOTION_TRIM':'preserve'}),('tf32',{'HYMOTION_PRECISION':'tf32'}),('tf32_compile',{'HYMOTION_PRECISION':'tf32','HYMOTION_TORCH_COMPILE':'1'}),('linear_fp16',{'HYMOTION_PRECISION':'linear_fp16'}),('linear_fp16_compile',{'HYMOTION_PRECISION':'linear_fp16','HYMOTION_TORCH_COMPILE':'1'}),('linear_fp16_scaled',{'HYMOTION_PRECISION':'linear_fp16','HYMOTION_FP16_SCALE':'1'}),('linear_fp16_scaled_compile',{'HYMOTION_PRECISION':'linear_fp16','HYMOTION_FP16_SCALE':'1','HYMOTION_TORCH_COMPILE':'1'}),('gpu_post',{'HYMOTION_GPU_POST':'1'}),('direct',{'DIRECT':'1'}),('ab2_10',{'HYMOTION_SOLVER':'ab2','STEPS':'10'}),('ab2_12',{'HYMOTION_SOLVER':'ab2','STEPS':'12'}),('euler_12',{'STEPS':'12'}),('cfg_tail3',{'HYMOTION_CFG_TAIL':'3'}),('cfg_tail4',{'HYMOTION_CFG_TAIL':'4'})]
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--only',nargs='*');ap.add_argument('--humanml',action='store_true');ap.add_argument('--out',type=Path,default=OUT);a=ap.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    jobs=[dict(action=act,chinese=zh,text=text,frames=n,seed=seed) for act,zh,text in PROMPTS for n in (60,120,180,240,360) for seed in (0,1)]
    jobs += [dict(action=act,chinese=zh,text=text,frames=90,seed=0) for act,zh,text in PROMPTS]
    if a.humanml:
        from serve.benchmark_hymotion_perf import load_captions
        captions=load_captions('/home/cxm2/data/HumanML3D/HumanML3D/texts')
        jobs=[dict(action='humanml_'+p['id'],chinese=p['chinese'],text=p['text'],frames=n,seed=seed) for p in captions for n in (60,120,180,240,360) for seed in (10,20,30)]
        (out/'caption_sources.json').write_text(json.dumps(captions,ensure_ascii=False,indent=2))
        ref=out/'baseline';ref.mkdir(exist_ok=True)
        for job in jobs:
            stem=f"{job['action']}_n{job['frames']}_s{job['seed']}"
            target=ROOT/'outputs/hymotion_perf_issue6_20261204/fp32'/('baseline_'+stem+'.npy')
            if not target.is_file():raise FileNotFoundError(target)
            if not (ref/(stem+'.npy')).exists():(ref/(stem+'.npy')).symlink_to(target)
    (out/'protocol.json').write_text(json.dumps(dict(baseline='c8f8b2d FP32 Euler16',jobs=jobs,primary_endpoint='/generate NPY; use_cache=false; text cache on; GPU0 for all candidates',gates=dict(xyz_max_m=.01,xyz_rms_m=.002,rotation_max_deg=1),duration_cell_n=(24 if a.humanml else 10),historical_reference=a.humanml,precision='FP32 state, Norm/RoPE/AdaLN; FP16 only block Linear and SDPA'),ensure_ascii=False,indent=2))
    planned=[name for name,_ in TRIALS if not a.only or name in a.only]
    if not planned:raise ValueError('No matching trial names')
    if 'baseline' not in planned:
        for job in jobs:
            stem=f"{job['action']}_n{job['frames']}_s{job['seed']}"
            if not (out/'baseline'/(stem+'.npy')).is_file():raise FileNotFoundError('Run baseline first: '+stem)
    session=requests.Session();session.trust_env=False;statuses=[]
    for name,extra in TRIALS:
        if a.only and name not in a.only:continue
        directory=out/name
        if directory.exists():raise RuntimeError('Do not overwrite '+str(directory))
        directory.mkdir();sock=socket.socket()
        try:
            if sock.connect_ex(('127.0.0.1',8020))==0:raise RuntimeError('Probe port8020 occupied')
        finally:sock.close()
        env=os.environ.copy();env['PYTHONDONTWRITEBYTECODE']='1'
        for k in list(env):
            if k.startswith('HYMOTION_'):del env[k]
        env.update(MOTION_BACKEND='hymotion_lite',HYMOTION_DEVICE='cuda:0',HYMOTION_DTYPE='fp32',HYMOTION_PROFILE='1',HYMOTION_GPU_POST='0',HYMOTION_TORCH_COMPILE='0',HYMOTION_STARTUP_TIMEOUT='900',HYMOTION_WORKER_LOG=str(directory/'worker.log'),HYMOTION_TEXT_CACHE='1',HYMOTION_IPC='npz',HYMOTION_FAST_FLOOR='1',HYMOTION_ROPE_DEVICE_CACHE='1',MOTION_CACHE='0',TORCHINDUCTOR_CACHE_DIR=str(out/'compile_cache'),TRITON_CACHE_DIR=str(out/'compile_cache/triton'))
        env.update(extra);direct=extra.get('DIRECT')=='1';steps=int(extra.get('STEPS','16'))
        if direct:
            env.update(PYTHONPATH=os.pathsep.join((str(ROOT),str(ROOT/'serve'),'/home/cxm2/data/HY-Motion-1.0')),USE_HF_MODELS='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(ROOT/'outputs/hymotion_issue4_20261204/hf_cache'),HYMOTION_MODEL_DIR=str(ROOT/'vendor/hymotion_assets/HY-Motion-1.0-Lite'))
        command=[('/home/cxm2/data/conda_envs/hymotion/bin/python' if direct else str(ROOT/'.dart-env/bin/python')),'-m','uvicorn',('serve.hymotion_direct:app' if direct else 'serve.generate_server:app'),'--host','127.0.0.1','--port','8020']
        log=(directory/'server.log').open('w');tick=time.perf_counter();process=subprocess.Popen(command,env=env,cwd=('/home/cxm2/data/HY-Motion-1.0' if direct else ROOT),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        status=dict(name=name,pid=process.pid,config=extra)
        try:
            for _ in range(900):
                if process.poll() is not None:raise RuntimeError('Probe startup exited')
                try:
                    r=session.get('http://127.0.0.1:8020/health',timeout=1)
                    if r.status_code==200:break
                except requests.RequestException:pass
                time.sleep(1)
            else:raise RuntimeError('Probe startup timeout')
            status.update(health=r.json(),startup_wall_s=time.perf_counter()-tick)
            for n in (60,120,180,240,360):
                r=session.post('http://127.0.0.1:8020/generate',json=dict(text=PROMPTS[0][2],num_frames=n,seed=999,sampling_steps=steps,use_cache=False),timeout=180);r.raise_for_status()
            with (directory/'results.jsonl').open('w') as records:
                for i in np.random.default_rng(20261204).permutation(len(jobs)):
                    job=jobs[i];stem=f"{job['action']}_n{job['frames']}_s{job['seed']}";row=dict(job,stem=stem,variant=name)
                    tick=time.perf_counter();r=session.post('http://127.0.0.1:8020/generate',json=dict(text=job['text'],num_frames=job['frames'],seed=job['seed'],sampling_steps=steps,guidance_scale=5,use_cache=False),timeout=180);elapsed=time.perf_counter()-tick;r.raise_for_status()
                    assert r.headers['X-Motion-Cache']=='BYPASS'
                    result=np.load(io.BytesIO(r.content),allow_pickle=True).item()
                    for key in ('motion','native_rot6d','local_rot_mats','transl'):assert np.isfinite(result[key]).all()
                    assert result['motion'].shape==(1,22,3,job['frames'])
                    np.save(directory/(stem+'.npy'),result)
                    row.update(success=True,http_s=elapsed,fps=job['frames']/elapsed,meta=result['segment_meta'][0])
                    if name!='baseline':row['difference']=differences(np.load(out/'baseline'/(stem+'.npy'),allow_pickle=True).item(),result)
                    records.write(json.dumps(row,ensure_ascii=False)+'\n');records.flush();print(name,stem,round(elapsed,3),row.get('difference',{}).get('xyz_max_m'),flush=True)
            status['complete']=True
        except Exception as e:status.update(complete=False,error=repr(e));print('FAILED',name,repr(e),flush=True)
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            log.close();(directory/'status.json').write_text(json.dumps(status,indent=2));statuses.append(status)
            print('TRIAL_COMPLETE',name,status,flush=True)
    (out/'statuses.json').write_text(json.dumps(statuses,indent=2));print('DEEP_PROBES_COMPLETE',flush=True)
if __name__=='__main__':main()
