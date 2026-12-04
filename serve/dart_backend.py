"""DART subprocess bridge and protocol-compatible NumPy export."""
import io
import json
import os
from pathlib import Path
import selectors
import subprocess
import threading

import numpy as np

ROTATION_KEYS = ('local_rot_mats', 'head_rot_mats', 'left_wrist_rot_mats', 'right_wrist_rot_mats', 'global_orient', 'transl')


def pack_chunks(chunks):
    if not chunks or not chunks[-1].get('done'):
        raise ValueError('Incomplete DART response')
    fps = chunks[0]['fps']
    for index, c in enumerate(chunks):
        n = c['segment_frames']
        if c['fps'] != fps or c['segment_index'] != index:
            raise ValueError('DART segment order/fps mismatch')
        if np.asarray(c['motion']).shape != (22, 3, n):
            raise ValueError('Invalid DART motion shape')
        for key in ROTATION_KEYS:
            arr = np.asarray(c[key])
            expected = (n,22,3,3) if key == 'local_rot_mats' else ((n,3) if key == 'transl' else (n,3,3))
            if arr.shape != expected or not np.isfinite(arr).all():
                raise ValueError('Invalid DART '+key)
    motion = np.concatenate([c['motion'] for c in chunks], axis=-1).astype(np.float32)[None]
    result = dict(backend=chunks[0].get('backend','dart'), variant=chunks[0]['variant'], motion=motion, fps=fps, lengths=np.array([motion.shape[-1]]), text=[[c['text'] for c in chunks]], num_samples=1, num_repetitions=1, coordinate_system=chunks[0]['coordinate_system'])
    for key in ROTATION_KEYS:
        result[key] = np.concatenate([c[key] for c in chunks], axis=0).astype(np.float32)[None]
    result['robot'] = dict(joints_xyz=motion)
    for key in ('root_pos','root_rot_ang','root_yaw'):
        result['robot'][key] = np.concatenate([c['robot'][key] for c in chunks],axis=0).astype(np.float32)[None]
    result['robot']['next_root_rot_ang'] = chunks[-1]['robot']['next_root_rot_ang']
    if any('meta' in c for c in chunks):
        result['segment_meta'] = [c.get('meta', {}) for c in chunks]
    if all('native_rot6d' in c for c in chunks):
        result['native_rot6d'] = np.concatenate([c['native_rot6d'] for c in chunks],axis=0).astype(np.float32)[None]
    for key in ('source_metadata','streaming_mode','continuation_supported'):
        if key in chunks[0]: result[key] = chunks[0][key]
    return result


class DartBackend:
    def __init__(self):
        root = Path(__file__).resolve().parents[1]
        dart = Path(os.getenv('DART_ROOT',str(root/'vendor/DART_upstream'))).resolve()
        python = os.getenv('DART_PYTHON',str(root/'.dart-env/bin/python'))
        env = os.environ.copy()
        env['PYTHONPATH'] = os.pathsep.join([str(dart), env.get('DART_PYTORCH3D_ROOT','/home/cxm2/data/pytorch3d')])
        log = Path(os.getenv('DART_WORKER_LOG',str(root/'outputs/dart_worker.log')))
        log.parent.mkdir(parents=True,exist_ok=True)
        self.logfile = log.open('a')
        self.process = subprocess.Popen([python,str(root/'serve/dart_worker.py')],cwd=dart,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.logfile,text=True,bufsize=1)
        self.lock = threading.Lock()
        try:
            hello = self._read(300)
            if not hello.get('ready'):
                raise RuntimeError(str(hello))
            self.fps = hello['fps']
        except Exception:
            self.close()
            raise

    def _read(self, timeout=120):
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ)
            if not selector.select(timeout):
                self.close()
                raise RuntimeError('Inference worker timed out; restart service')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('Inference worker exited; see log')
        obj = json.loads(line)
        if 'error' in obj:
            raise RuntimeError(obj['error'])
        return obj

    def rpc(self, op, **kwargs):
        self.process.stdin.write(json.dumps(dict(op=op,**kwargs))+'\n')
        self.process.stdin.flush()
        return self._read()

    def chunks(self, req):
        with self.lock:
            self.rpc('begin', request=req)
            try:
                while True:
                    chunk = self.rpc('step')
                    yield chunk
                    if chunk['done']:
                        break
            finally:
                if self.process.poll() is None:
                    self.rpc('cancel')

    def sample(self, req):
        result = pack_chunks(list(self.chunks(req)))
        buffer = io.BytesIO()
        np.save(buffer,result)
        return buffer.getvalue()

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try: self.process.wait(timeout=10)
            except subprocess.TimeoutExpired: self.process.kill(); self.process.wait()
        self.logfile.close()
