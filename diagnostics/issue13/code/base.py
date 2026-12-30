from common import *
from round5.loopback import verify_archive

assert verify_archive(Path(os.environ["ORIG"]) / "code") == 72
import os, subprocess as sp, time, signal, requests, json, fcntl
from pathlib import Path

e = os.environ
lock = open(e["O"] + "/.motion_studio_lite.lock", "a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
assert (
    int(
        sp.check_output(
            "nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits".split()
        )
    )
    > 19200
)
src = e["ORIG"] + "/code"
c = str(D / "tmp")
d = e["TMPDIR"]
env = dict(
    e,
    CUDA_VISIBLE_DEVICES="0",
    HYMOTION_DEVICE="cuda:0",
    HYMOTION_MODEL_DIR=e["HYC"],
    HYMOTION_PYTHON=e["HY"],
    HYMOTION_ROOT=e["HYROOT"],
    HYMOTION_WORKER_LOG=d + "/worker.log",
    MOTION_SERVER_PYTHON=e["V2P"],
    PYTHONPATH=src,
    PYTHONDONTWRITEBYTECODE="1",
    MOTION_HOST="127.0.0.1",
    MOTION_PORT="18739",
    MOTION_CACHE="0",
    HYMOTION_STARTUP_TIMEOUT="780",
    HYMOTION_GPU_POST="1",
    HYMOTION_TORCH_COMPILE="1",
    HYMOTION_COMPILE_PROFILE="0",
    TORCHINDUCTOR_COMPILE_THREADS="2",
    TORCHINDUCTOR_CACHE_DIR=c + "/inductor",
    TRITON_CACHE_DIR=c + "/triton",
    TMPDIR=d,
    MPLCONFIGDIR=d + "/mpl",
)
env.pop("HYMOTION_PREWARM_FILE", None)
url = "http://127.0.0.1:18739"
s = requests.Session()
s.trust_env = False
p = sp.Popen(
    ["bash", "serve/start_hymotion_production.sh"],
    cwd=src,
    env=env,
    start_new_session=True,
    stdout=open(D / "logs/server.log", "w"),
    stderr=sp.STDOUT,
)

try:
    for _ in range(420):
        assert p.poll() is None
        try:
            h = s.get(url + "/health", timeout=3)
            if h.ok:
                j = h.json()
                assert (
                    j["default_sampling_steps"] == 16
                    and j["torch_compile"]
                    and not j["continuation_supported"]
                )
                break
        except requests.RequestException:
            pass
        time.sleep(2)
    else:
        raise TimeoutError
    for n in [90, 180]:
        for q, text in prompts.items():
            for seed in seeds:
                f = D / "raw" / (name("A", q, n, seed) + ".npy")
                if f.exists():
                    check(f.read_bytes(), q, n, seed)
                    continue
                r = s.post(
                    url + "/generate",
                    json=dict(
                        text=text,
                        seed=seed,
                        num_frames=n,
                        sampling_steps=16,
                        guidance_scale=5.0,
                        use_cache=False,
                    ),
                    timeout=150,
                )
                assert r.status_code == 200 and r.headers.get("X-Motion-Cache") == "BYPASS", (
                    r.status_code,
                    r.content[:130],
                )
                check(r.content, q, n, seed)
                with f.open("xb") as fp:
                    fp.write(r.content)
            print(time.strftime("%T"), "A", q, n, flush=True)
    print("A COMPLETE")
finally:
    if p.poll() is None:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)
