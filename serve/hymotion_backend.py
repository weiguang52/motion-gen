"""Optional stateless HY Lite backend using the existing isolated JSON bridge."""
import os
import json
import selectors
import time
from serve.hymotion_ipc import decode_packet,MAX_BYTES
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
        start=time.perf_counter()
        self.process=subprocess.Popen([python,str(root/'serve/hymotion_worker.py')],cwd=source,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.logfile,text=False,bufsize=0)
        self.lock=threading.Lock()
        self._buffer=bytearray()
        self._line_limit=MAX_BYTES if env.get("HYMOTION_IPC")=="json" else 65536
        try:
            hello=self._read(int(os.getenv('HYMOTION_STARTUP_TIMEOUT','300')))
            if not hello.get('ready'):raise RuntimeError(str(hello))
            self.fps=hello['fps'];self.startup_s=hello['startup_s']
            self.startup_geometry=hello.get('startup_geometry',{})
            self.startup_wall_s=time.perf_counter()-start
        except Exception:
            self.close();raise

    def _read(self,timeout=120):
        deadline=time.monotonic()+timeout
        def more():
            remaining=deadline-time.monotonic()
            if remaining<=0:raise RuntimeError('HY worker read timeout')
            with selectors.DefaultSelector() as selector:
                selector.register(self.process.stdout,selectors.EVENT_READ)
                if not selector.select(remaining):raise RuntimeError('HY worker read timeout')
            data=os.read(self.process.stdout.fileno(),65536)
            if not data:raise RuntimeError('HY worker closed the IPC pipe')
            self._buffer.extend(data)
        while b'\n' not in self._buffer:
            if len(self._buffer)>self._line_limit:raise RuntimeError('IPC header too large')
            more()
        line,_,remaining=self._buffer.partition(b'\n');self._buffer=bytearray(remaining)
        if len(line)>self._line_limit:raise RuntimeError('IPC header too large')
        obj=json.loads(line)
        if 'npz_bytes' in obj:
            n=obj['npz_bytes']
            if not isinstance(n,int) or not 0<n<=MAX_BYTES:raise RuntimeError('Invalid IPC frame length')
            while len(self._buffer)<n:more()
            data=bytes(self._buffer[:n]);del self._buffer[:n]
            obj=decode_packet(data)
        if 'error' in obj:raise RuntimeError(obj['error'])
        return obj

    def rpc(self,op,**kwargs):
        self.process.stdin.write((json.dumps(dict(op=op,**kwargs))+'\n').encode())
        self.process.stdin.flush()
        try:
            return self._read(timeout=int(os.getenv('HYMOTION_REQUEST_TIMEOUT','120')))
        except Exception:
            self.close()
            raise

    def chunks(self,req):
        with self.lock:
            yield self.rpc('generate',request=req)
