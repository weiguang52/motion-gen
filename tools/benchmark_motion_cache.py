"""Real /generate cache-hit vs inference timing; never label hits as generation."""
import argparse, hashlib, io, json, time
from pathlib import Path
import numpy as np
import requests


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--url',default='http://127.0.0.1:8018');ap.add_argument('--out',required=True);ap.add_argument('--sampling_steps',type=int,default=16);args=ap.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    session=requests.Session();session.trust_env=False
    prompts=['A person stands still and nods their head repeatedly.', 'A person stands still and waves their right hand.', 'A person stands still and waves their left hand.', 'A person stands still.']
    rows=[]
    for pi,text in enumerate(prompts):
        for seconds in (2,4):
            body=dict(text=text,num_frames=seconds*30,sampling_steps=args.sampling_steps,seed=10,use_cache=True)
            def call(req):
                t=time.perf_counter();r=session.post(args.url+'/generate',json=req,timeout=90);elapsed=time.perf_counter()-t;r.raise_for_status()
                return r.content,r.headers.get('X-Motion-Cache'),elapsed
            payload,status,elapsed=call(body);assert status=='MISS',(status,text,seconds)
            data=np.load(io.BytesIO(payload),allow_pickle=True).item();assert data['motion'].shape==(1,22,3,seconds*30)
            assert np.isfinite(data['motion']).all()
            (out/f'p{pi}_{seconds}s.npy').write_bytes(payload)
            if pi==0 and seconds==2 and (out/'before_cache_code.npy').exists():
                old=np.load(out/'before_cache_code.npy',allow_pickle=True).item()
                for key in ['motion','local_rot_mats','transl','native_rot6d']:
                    np.testing.assert_array_equal(old[key],data[key])
            for mode,n,enabled in [('HIT',30,True),('BYPASS',3,False)]:
                for repeat in range(n):
                    content,got,lat=call(dict(body,use_cache=enabled));assert got==mode,(got,mode)
                    if mode=='HIT':assert content==payload
                    else:
                        new=np.load(io.BytesIO(content),allow_pickle=True).item()
                        np.testing.assert_array_equal(new['motion'],data['motion'])
                    row=dict(prompt_index=pi,text=text,seconds=seconds,frames=seconds*30,mode=mode,repeat=repeat,http_s=lat,bytes=len(content));rows.append(row)
            print('CACHE_BENCH',pi,seconds,flush=True)
    summary=[]
    for sec in (2,4):
        for mode in ('HIT','BYPASS'):
            a=np.array([r['http_s'] for r in rows if r['seconds']==sec and r['mode']==mode])
            summary.append(dict(seconds=sec,mode=mode,n=len(a),mean_ms=float(a.mean()*1000),p50_ms=float(np.median(a)*1000),p95_ms=float(np.percentile(a,95)*1000),max_ms=float(a.max()*1000)))
    result=dict(summary=summary,rows=rows,before_after_arrays_bitexact=True if (out/'before_cache_code.npy').exists() else None,cache_hit_bytes_identical=True,measurement='server-local persistent HTTP session; full NPY receipt; initialization and first fill excluded; HIT is retrieval, BYPASS is actual generation')
    (out/'cache_benchmark.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
