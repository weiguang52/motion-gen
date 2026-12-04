"""Optional stateless HY Lite backend using the existing isolated JSON bridge."""
import os
from pathlib import Path
import subprocess
import threading
from serve.dart_backend import DartBackend


class HYMotionBackend(DartBackend):
    def __init__(self):
        root=Path(__file__).resolve().parents[1]
        source=Path(os.getenv('HYMOTION_ROOT','/home/cxm2/data/HY-Motion-1.0')).resolve()
        env=os.environ.copy()
        env.update(PYTHONPATH=str(source),USE_HF_MODELS='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
        env['HF_HOME']=str(root/'outputs/hymotion_issue4_20261204/hf_cache')
        env['HYMOTION_MODEL_DIR']=os.getenv('HYMOTION_MODEL_DIR',str(root/'vendor/hymotion_assets/HY-Motion-1.0-Lite'))
        log=Path(os.getenv('HYMOTION_WORKER_LOG',str(root/'outputs/hymotion_worker.log')))
        log.parent.mkdir(parents=True,exist_ok=True);self.logfile=log.open('a')
        python=os.getenv('HYMOTION_PYTHON','/home/cxm2/data/conda_envs/hymotion/bin/python')
        self.process=subprocess.Popen([python,str(root/'serve/hymotion_worker.py')],cwd=source,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.logfile,text=True,bufsize=1)
        self.lock=threading.Lock()
        try:
            hello=self._read(300)
            if not hello.get('ready'):raise RuntimeError(str(hello))
            self.fps=hello['fps'];self.startup_s=hello['startup_s']
        except Exception:
            self.close();raise

    def chunks(self,req):
        with self.lock:
            yield self.rpc('generate',request=req)
