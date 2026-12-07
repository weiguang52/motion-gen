import os,sys,json,time,traceback
from pathlib import Path
root=Path('<DATA_ROOT>/motion-gen');work=root/'outputs/issue9_standard_code';out=work/'outputs/hymotion_1b_issue9_20261207'
os.environ.update(HYMOTION_DEVICE='cuda:0',HYMOTION_DTYPE='fp32',HYMOTION_GPU_POST='1',HYMOTION_TORCH_COMPILE='0',HYMOTION_MODEL_DIR='<DATA_ROOT>/HY-Motion-1.0/ckpts/tencent/HY-Motion-1.0',HYMOTION_PROFILE='1',USE_HF_MODELS='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
sys.path[:0]=[str(work/'serve'),'<DATA_ROOT>/HY-Motion-1.0'];os.chdir('<DATA_ROOT>/HY-Motion-1.0')
import torch
from hymotion_worker import Runtime
variant=sys.argv[1]
os.environ['HYMOTION_TEXT_CACHE']='0'
if variant=='lite':os.environ['HYMOTION_MODEL_DIR']=str(root/'vendor/hymotion_assets/HY-Motion-1.0-Lite')
start=time.perf_counter();result={'variant':variant,'path':'full-resident direct Runtime, not HTTP; compile0; uncached text'}
try:
 with torch.inference_mode():
  runtime=Runtime();result['startup_s']=time.perf_counter()-start;result['startup_peak_allocated']=torch.cuda.max_memory_allocated(0);result['startup_peak_reserved']=torch.cuda.max_memory_reserved(0)
  rows=[]
  prompts=json.loads((out/'protocol.json').read_text())['jobs']
  prompts=[j for j in prompts if j['group']=='core' and j['seed']==0]
  for repeat in range(2):
   for j in prompts:
    tick=time.perf_counter();v=runtime.generate(dict(text=j['text'],num_frames=j['frames'],seed=0,sampling_steps=16,guidance_scale=5))
    rows.append(dict(action=j['action'],repeat=repeat,frames=j['frames'],wall_s=time.perf_counter()-tick,meta=v['meta']))
  result.update(success=True,requests=rows)
except Exception as e:result.update(success=False,error=repr(e));traceback.print_exc()
finally:
 result.update(elapsed_s=time.perf_counter()-start,peak_allocated=torch.cuda.max_memory_allocated(0),peak_reserved=torch.cuda.max_memory_reserved(0))
 (out/('online_'+variant+'.json')).write_text(json.dumps(result,indent=2));print('PROBE_COMPLETE',result.get('success'),result.get('error'),flush=True)
