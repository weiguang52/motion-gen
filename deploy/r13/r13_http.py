"""Single-worker bridge for the frozen R13 A installation. Private network only."""
import os, sys, json, tempfile, fcntl, threading, base64, secrets, subprocess, socket
from weights import CONFIG, verify, restore
from pathlib import Path
sys.path.insert(0,os.environ["M"])
from fastapi import FastAPI, Response, HTTPException
import uvicorn
import numpy as np

ROLE = CONFIG["variant"]
COMMIT = CONFIG["runtime_commit"]
if sys.argv[1:] not in ([], ["--test"], ["--check"], ["--restore"]):
    raise SystemExit("usage: bash start.sh [--test|--check|--restore]")
test = sys.argv[1:] == ["--test"]
host = "127.0.0.1" if test else os.getenv("R13_HOST", "127.0.0.1")
port = 18001 if test else int(os.getenv("R13_PORT", "18000"))
out=Path(os.environ["O"])
if subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()!=COMMIT:
    raise SystemExit("Wrong frozen runtime version; check M in the environment file")
subprocess.run(["git","diff","--quiet",COMMIT,"--","round*","serve"],check=True)
verify()
from round10.data import root as training_root
target = training_root() / "core" / "20261213" / "c720.npz"
if sys.argv[1:] == ["--restore"]:
    restore(target)
    print("Verified",target)
    sys.exit(0)
verify(target)
if sys.argv[1:] == ["--check"]:
    from round10.binding import verified
    from round11.binding import lock as selection
    from round14.replay import load
    from round13.client import runtime
    from round1.codec import sha256
    model, record = verified(20261213)
    if not (selection()["models"]["20261213"] == record["sha256"] == CONFIG["adapter_sha256"]):
        raise ValueError("Unexpected selection")
    if sha256(Path(os.environ["HYC"])/"latest.ckpt") != CONFIG["base_sha256"]:
        raise ValueError("Wrong Lite model")
    if load()[2][CONFIG["prefix"]].shape != (CONFIG["history_frames"],201):
        raise ValueError("Invalid history")
    runtime(ROLE)
    print("Verified runtime", ROLE, len(model.state_dict()), target)
    sys.exit(0)
with socket.socket() as probe:
    if probe.connect_ex((host,port))==0:raise SystemExit("Port in use. Check the running service.")
lock=(out/".motion_studio_r13.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
free=int(subprocess.check_output(["nvidia-smi","-i","1","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True))
if free<=19200:raise SystemExit("GPU 1 requires >19200 MiB free")
from round14.replay import load
from round13.client import runtime,session
hist=load()[2][CONFIG["prefix"]]
if hist.shape!=(20,201) or not np.isfinite(hist).all():raise SystemExit("Invalid N01")
history=base64.b64encode(hist.astype("<f4").tobytes()).decode("ascii")
_,src,entry=runtime(ROLE)
app=FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
guard=threading.Lock()

@app.get("/health")
def health():
    return dict(status="ok",variant=ROLE,fps=CONFIG["fps"],num_frames=CONFIG["frames"],streaming=False)

@app.post("/generate")
def generate(body:dict):
    text=body.get("text")
    n=body.get("num_frames")
    seed=body.get("seed",secrets.randbelow(2147483646)+1)
    if (set(body)-{"text","num_frames","seed"} or type(text)!=str or not 1<=len(text.strip())<=200
        or any(ord(c)<32 for c in text) or type(n)!=int or n not in CONFIG["frames"]
        or type(seed)!=int or not 1<=seed<=2147483646):
        raise HTTPException(422,"Expected text, num_frames (75/90/180) and optional seed")
    if not guard.acquire(False):raise HTTPException(429,"R13 is busy")
    try:
        packet=dict(text=text.strip(),num_frames=n,seed=seed,sampling_steps=CONFIG['sampling_steps'],guidance_scale=CONFIG['guidance_scale'],use_cache=False,history=history)
        r=client.post(url,json=packet,timeout=125,allow_redirects=False)
        if r.status_code!=200 or r.headers.get("X-Motion-Cache")!="BYPASS" or not r.content.startswith(b"\x93NUMPY"):
            raise HTTPException(502,"Invalid inference response")
        return Response(r.content,media_type="application/octet-stream",headers={"X-Motion-Variant":ROLE,"Content-Disposition":"attachment; filename=results.npy"})
    finally:guard.release()

with tempfile.TemporaryDirectory(prefix="round13_handoff_",dir=out) as tmp:
    os.environ["K13"]=tmp
    path=Path(tmp)
    (path/"tmp").mkdir()
    os.environ["TMPDIR"]=str(path/"tmp")
    with session(ROLE,path,src,entry) as (client,url,_):
        init=json.loads((path/"startup.json").read_text())
        if init["profile_launches"]!=16 or len(init["probes"])!=7:raise SystemExit("Startup probes failed")
        uvicorn.run(app,host=host,port=port,workers=1,access_log=False)
