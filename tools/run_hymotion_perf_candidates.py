"""Serial, isolated candidate trials; never restarts production baseline8018."""
import argparse,json,os,signal,subprocess,time
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/hymotion_perf_issue6_20261204'


def main():
    global OUT
    ap=argparse.ArgumentParser();ap.add_argument("--rope_trials",action="store_true");ap.add_argument("--initial_candidate_pid",type=int);ap.add_argument("--out",type=Path,default=OUT);args=ap.parse_args()
    OUT=args.out.resolve()
    if not args.rope_trials and args.initial_candidate_pid is None:ap.error("Provide --initial_candidate_pid for the owned port8020 candidate")
    os.chdir(ROOT);s=requests.Session();s.trust_env=False;statuses=[]
    for _ in range(450):
        initial_log=OUT/'fp32_benchmark.log'
        if initial_log.exists() and 'PERF_COMPLETE fp32_opt' in initial_log.read_text():break
        time.sleep(2)
    else:raise RuntimeError('FP32 benchmark incomplete')
    if not args.rope_trials:
        old=args.initial_candidate_pid
        cmd=Path(f'/proc/{old}/cmdline').read_bytes()
        assert b'8020' in cmd and b'uvicorn' in cmd
        os.kill(old,signal.SIGTERM)
        for _ in range(60):
            try:s.get('http://127.0.0.1:8020/health',timeout=1)
            except requests.RequestException:break
            time.sleep(1)
        else:raise RuntimeError('Old candidate port did not close')
    trials=[('fp32_rope','fp32','0'),('compile_cuda','fp32','1')] if args.rope_trials else [('bf16','bf16','0'),('compile_fp32','fp32','1')]
    for name,_,_ in trials:
        if (OUT/name/'results.jsonl').exists():raise RuntimeError('Existing results: select a fresh --out directory')
    try:
        s.get('http://127.0.0.1:8020/health',timeout=1)
        raise RuntimeError('Port8020 is occupied; refuse duplicate startup')
    except requests.RequestException:pass
    for name,dtype,compile_flag in trials:
        env=os.environ.copy();env.update(MOTION_BACKEND='hymotion_lite',HYMOTION_DEVICE='cuda:0',HYMOTION_DTYPE=dtype,HYMOTION_TORCH_COMPILE=compile_flag,HYMOTION_STARTUP_TIMEOUT='900',HYMOTION_WORKER_LOG=str(OUT/(name+'_worker.log')),HYMOTION_TEXT_CACHE='1',HYMOTION_IPC='npz',HYMOTION_FAST_FLOOR='1',HYMOTION_ROPE_DEVICE_CACHE='1' if args.rope_trials else '0',MOTION_CACHE='0',TORCHINDUCTOR_CACHE_DIR=str(OUT/'compile_cache'),TRITON_CACHE_DIR=str(OUT/'compile_cache/triton'))
        log=(OUT/(name+'_server.log')).open('w');started=time.perf_counter()
        process=subprocess.Popen([str(ROOT/'.dart-env/bin/python'),'-m','uvicorn','serve.generate_server:app','--host','127.0.0.1','--port','8020'],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        status=dict(profile=name,dtype=dtype,compile=compile_flag=='1',startup_ok=False)
        try:
            for _ in range(900):
                if process.poll() is not None:raise RuntimeError('Candidate startup process exited')
                try:
                    health=s.get('http://127.0.0.1:8020/health',timeout=1)
                    if health.status_code==200:break
                except requests.RequestException:pass
                time.sleep(1)
            else:raise RuntimeError('Candidate startup exceeded 900s')
            status.update(startup_ok=True,wall_startup_s=time.perf_counter()-started,health=health.json())
            test=s.post('http://127.0.0.1:8020/generate',json=dict(text='A person stands still.',num_frames=60,seed=999,sampling_steps=16,use_cache=False),timeout=120);test.raise_for_status()
            with (OUT/(name+'_benchmark.log')).open('w') as benchmark_log:
                subprocess.run([str(ROOT/'.dart-env/bin/python'),'-m','serve.benchmark_hymotion_perf','--out',str(OUT/name),'--label',name,'--reference',str(OUT/'fp32')],stdout=benchmark_log,stderr=subprocess.STDOUT,check=True)
            status['benchmark_complete']=True
        except Exception as e:
            status.update(error=type(e).__name__+': '+str(e),benchmark_complete=False)
            print(name,'FAILED',status['error'],flush=True)
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            log.close()
            statuses.append(status);(OUT/('rope_status.json' if args.rope_trials else 'candidate_status.json')).write_text(json.dumps(statuses,indent=2))
            print('PROFILE_COMPLETE',name,status,flush=True)
    print('CANDIDATE_TRIALS_COMPLETE',flush=True)

if __name__=='__main__':main()
