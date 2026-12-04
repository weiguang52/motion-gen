"""Optional HY-only direct FastAPI probe; leaves the existing multi-backend app intact."""
import contextlib,io,json,os,sys,threading,time
from pathlib import Path
import numpy as np
from fastapi import FastAPI,HTTPException
from fastapi.responses import Response
from pydantic import BaseModel,Field,ConfigDict
from serve.dart_backend import pack_chunks
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'serve'))
app=FastAPI()
class Request(BaseModel):
    model_config=ConfigDict(extra='forbid')
    text:str=Field(min_length=1,max_length=200)
    num_frames:int=Field(ge=20,le=360)
    seed:int=Field(default=0,ge=0,le=2147483646)
    sampling_steps:int=Field(default=16,ge=1,le=100)
    guidance_scale:float=Field(default=5,gt=0,le=20)
    use_cache:bool=False
    continue_from_previous:bool=False
@app.on_event('startup')
def startup():
    from hymotion_worker import Runtime
    start=time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):app.state.runtime=Runtime()
    app.state.lock=threading.Lock();app.state.startup=time.perf_counter()-start
@app.get('/health')
def health():return dict(status='ok',backend='hymotion_direct',startup_s=app.state.startup)
@app.post('/generate')
def generate(req:Request):
    if req.use_cache or req.continue_from_previous:raise HTTPException(400,'Direct experimental endpoint supports stateless uncached requests only')
    with app.state.lock,app.state.runtime.torch.inference_mode(),contextlib.redirect_stdout(sys.stderr):
        chunk=app.state.runtime.generate(req.model_dump())
        result=pack_chunks([chunk]);buf=io.BytesIO();np.save(buf,result)
    return Response(content=buf.getvalue(),media_type='application/octet-stream',headers={'X-Motion-Cache':'BYPASS'})
