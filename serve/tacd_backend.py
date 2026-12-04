"""Separate TACD worker, preserving the HY-Lite16 baseline configuration."""
import os,subprocess,threading
from pathlib import Path
from serve.dart_backend import DartBackend


class TACDBackend(DartBackend):
    def __init__(self):
        root=Path(__file__).resolve().parents[1];assets=root/'vendor/tacd_assets'
        env=os.environ.copy()
        env.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',
                   HF_HOME=str(root/'outputs/tacd_issue5_20261204/hf_cache'))
        env['TACD_MODEL_DIR']=os.getenv('TACD_MODEL_DIR',str(assets/'TACD-HY-Motion-Lite'))
        env['TACD_LLM_DIR']=os.getenv('TACD_LLM_DIR',str(assets/'Qwen3-0.6B'))
        env['TACD_CLIP_DIR']=os.getenv('TACD_CLIP_DIR','/home/cxm2/data/HY-Motion-1.0/ckpts/clip-vit-large-patch14')
        log=Path(os.getenv('TACD_WORKER_LOG',str(root/'outputs/tacd_issue5_20261204/worker.log')))
        log.parent.mkdir(parents=True,exist_ok=True);self.logfile=log.open('a')
        python=os.getenv('TACD_PYTHON','/home/cxm2/data/conda_envs/hymotion/bin/python')
        self.process=subprocess.Popen([python,str(root/'serve/tacd_worker.py')],cwd=root,env=env,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.logfile,text=True,bufsize=1)
        self.lock=threading.Lock()
        try:
            hello=self._read(300)
            if not hello.get('ready'):raise RuntimeError(str(hello))
            self.fps=hello['fps'];self.startup_s=hello['startup_s']
        except Exception:
            self.close();raise

    def chunks(self,req):
        with self.lock:yield self.rpc('generate',request=req)
