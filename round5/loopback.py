"""Single-client /generate load test. Bind an ephemeral loopback port only for this process."""
import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import numpy as np

from round1.codec import check, sha256
from .clean import project, digest
from .text import plan_text

BASE = "f993bfa32dbf453e10275c10c3e024748cb0f335"
ROOT = Path(__file__).resolve().parents[1]


def verify_archive(source):
    check((source.parent/"commit").read_text().strip() == BASE, "wrong f993bfa archive")
    data = subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "-r", BASE, "--",
                                    "serve", "data_loaders", "model", "diffusion", "utils"], text=True)
    count = 0
    for line in data.splitlines():
        meta, path = line.split("\t", 1)
        if not path.endswith(".py"):
            continue
        b = (source/path).read_bytes()
        blob = hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
        check(blob == meta.split()[-1], "archive mismatch "+path)
        count += 1
    check(count > 20, "incomplete archive")
    return count


def cases():
    from round1.benchmark import ACTIONS
    from round4.baselines import datasets
    from .extra import CASES
    sets, past = datasets()
    pool = []
    used = set()

    def add(prompt):
        key = plan_text(prompt, True)[1]
        if prompt not in pool and key not in used:
            pool.append(prompt)
            used.add(key)

    for _, motion in ACTIONS:
        add("A person "+motion+".")
    for _, _, _, _, text in CASES:
        add(text)
    for item in sets["primary"]:
        if item["condition"] in ("rise", "hold"):
            add(item["prompt"])
    # Independent HumanML3D English captions fill the traffic matrix only.
    import re
    directory = Path(os.environ["HML_TEXT"])
    files = sorted(directory.glob("0*.txt"))
    for i in np.random.default_rng(815).permutation(len(files)):
        text = files[i].read_text(encoding="utf8").split("#")[0].strip()
        if (text.isascii() and 4 <= len(text.split()) <= 32
                and re.search(r"\b(?:hand[s]?|head|arms?|shoulders?|elbows?|wave[s]?|nods?)\b", text, re.I)
                and not re.search(r"\b(?:walk\w*|jumps?|runs?|chair|bench|stands?|kneels?|squats?)\b", text, re.I)):
            add(text)
        if len(pool) == 80:
            break
    check(len(pool) == len(used) == 80, "need 80 distinct clean motions")
    order = sorted(past)
    rows = [dict(text=p, num_frames=90 if i % 2 == 0 else 180, seed=12000+i,
                 prefix=order[(i*13+i//40) % 40]) for i, p in enumerate(pool)]
    return rows, past


def connection(role, folder, source, history_origin, *, entry=None, scratch=None):
    from serve.hymotion_backend import HYMotionBackend
    check(Path(sys.modules["serve.hymotion_backend"].__file__).parent == source/"serve",
          "f993bfa backend not selected")
    worker = HYMotionBackend.__new__(HYMotionBackend)
    worker.lock, worker._buffer, worker._line_limit = threading.Lock(), bytearray(), 65536
    worker.logfile = (folder/"worker.log").open("x")
    scratch = project()/"tmp" if scratch is None else scratch
    env = os.environ.copy()
    env.update(HYMOTION_DEVICE="cuda:0", HYMOTION_DEFAULT_STEPS="16",
               HYMOTION_MESH_BATCH_FRAMES="120", HYMOTION_TEXT_CACHE="1",
               HYMOTION_TEXT_CACHE_ENTRIES="64", HYMOTION_ROPE_DEVICE_CACHE="1",
               HYMOTION_FAST_FLOOR="1", HYMOTION_IPC="npz", HYMOTION_DTYPE="fp32",
               HYMOTION_TRIM="off", HYMOTION_PRECISION="strict", HYMOTION_SOLVER="euler",
               HYMOTION_CFG_TAIL="0", HYMOTION_GPU_POST="1", HYMOTION_PROFILE="0",
               HYMOTION_TORCH_COMPILE=str(int(role == "base")), HYMOTION_COMPILE_PROFILE="1",
               HYMOTION_COMPILE_MODE="reduce-overhead", TORCHINDUCTOR_COMPILE_THREADS="2",
               HYMOTION_MODEL_DIR=os.environ["HYC"], PYTHONPATH=os.environ["HYROOT"],
               MOTION_CACHE="0", USE_HF_MODELS="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               TORCHINDUCTOR_CACHE_DIR=str(scratch/("inductor_"+role)),
               TRITON_CACHE_DIR=str(scratch/"triton"))
    command = ([str(source/"serve/hymotion_worker.py")] if role == "base" else
               [str(entry or ROOT/"round5/entry.py"), "worker", role])
    if history_origin:
        check(role != "base", "no history present")
        command.append("--history-origin")
    launched = time.perf_counter()
    worker.process = subprocess.Popen([os.environ["HY"], "-Bu", *command], cwd=env["HYROOT"], env=env,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=worker.logfile, bufsize=0)
    try:
        hello = worker._read(timeout=900)
        check(hello["ready"] and hello["fps"] == 30, "bad worker handshake")
        hello["startup_wall_s"] = time.perf_counter()-launched
        return worker, hello
    except BaseException:
        worker.close()
        raise


def service(worker, role):
    import uvicorn
    from fastapi import FastAPI, Response
    from serve.generate_server import GenerateRequest, _hymotion_request
    from serve.motion_cache import MotionResponseCache

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    cache = MotionResponseCache()

    @app.post("/generate")
    def generate(body: dict):
        history = body.pop("history", None)
        req = _hymotion_request(GenerateRequest(**body))
        check(req["use_cache"] is False and (history is None) == (role == "base"), "wrong traffic")
        if history is not None:
            check(isinstance(history, str) and len(history) == 21440, "invalid history packet")
            req["history"] = history
        blob, status = cache.sample("hymotion_lite", req, worker.sample, enabled=False)
        return Response(content=blob, media_type="application/octet-stream", headers={
            "Content-Disposition": "attachment; filename=results.npy", "X-Motion-Cache": status})

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", workers=1))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    deadline = time.monotonic()+30
    while not server.started:
        check(thread.is_alive() and time.monotonic() < deadline, "failed to bind loopback")
        thread.join(.025)
    return server, thread, sock


def request(session, url, row, past, role, hit, *, capture=False):
    x = dict(row, sampling_steps=16, guidance_scale=5., use_cache=False)
    pid = x.pop("prefix")
    if role != "base":
        x["history"] = base64.b64encode(past[pid]["hy"].astype("<f4").tobytes()).decode("ascii")
    tick = time.perf_counter()
    r = session.post(url, json=x, timeout=120, allow_redirects=False)
    payload = r.content
    seconds = time.perf_counter()-tick
    r.raise_for_status()
    check(r.status_code == 200 and r.headers["X-Motion-Cache"] == "BYPASS", "response cache")
    # Only the NPY returned by the private process on our already-owned loopback
    # socket is loaded. Never pass arbitrary hosts or user uploads to this client.
    d = np.load(io.BytesIO(payload), allow_pickle=True).item()
    m = d["segment_meta"][0]
    n = row["num_frames"]
    check(d["fps"] == 30 and d["motion"].shape == (1, 22, 3, n)
          and d["local_rot_mats"].shape == (1, n, 22, 3, 3)
          and d["lengths"].tolist() == [n] and (hit is None or m["text_cache_hit"] == hit)
          and m["model_forward_calls"] == 16 and m["experimental_gpu_post"]
          and m["torch_compile"] and m["dtype"] == "fp32"
          and all(np.isfinite(d[k]).all() for k in ("motion", "global_orient",
                  "local_rot_mats", "native_rot6d", "transl")), "invalid benchmark response")
    if role == "base":
        check(m["compile_metrics"]["profiled_cuda_graph_launches"] > 0, "inactive base graph")
    else:
        check(m["graph_replays"] == 16 and m["merged_projections"] == 12 and d["variant"] == role,
              "wrong continuation graph")
    if capture:
        return d
    return dict(seed=x["seed"], frames=n, hit=hit, ms=seconds*1000, size=len(payload),
                motion_hash=hashlib.sha256(d["motion"].tobytes()).hexdigest(), meta=m)


def benchmark(role, out, rows, past, source, history_origin, *, entry=None, scratch=None, replay=None):
    import requests
    from round3.protocol import write
    worker, info = connection(role, out, source, history_origin, entry=entry, scratch=scratch)
    try:
        write(out/"startup.json", info)
        print("WARMUP", role, info["startup_s"], flush=True)
        server, thread, sock = service(worker, role)
        try:
            url = "http://127.0.0.1:"+str(sock.getsockname()[1])+"/generate"
            session = requests.Session()
            session.trust_env = False
            logs = []
            warm = "A person lifts one forearm and gently moves the wrist in a circle."
            for i, n in enumerate((90, 180)*3):
                request(session, url, dict(text=warm, seed=901+i, num_frames=n,
                        prefix="P01" if n == 90 else "P11"), past, role, i > 0)
            with (out/"timing.jsonl").open("x") as fp:
                for i, row in enumerate(rows):
                    pair = [request(session, url, row, past, role, hit) for hit in (False, True)]
                    check(all(r["meta"].get("history_origin", False) == history_origin for r in pair),
                          "wrong origin setting")
                    check(pair[0]["motion_hash"] == pair[1]["motion_hash"], "hot request changed motion")
                    for entry in pair:
                        fp.write(json.dumps(entry, allow_nan=False)+"\n")
                    fp.flush()
                    logs.extend(pair)
                    if i % 10 == 0:
                        print(role, i, *(round(r["ms"], 2) for r in pair), flush=True)
            if history_origin:
                from .recheck import verify_response
                (replay or verify_response)(session, url, request, role, past, out)
            session.close()
            if role != "base" and not history_origin:
                from .postcheck import audit
                audit(worker, role, out)
        finally:
            server.should_exit = True
            thread.join(12)
            sock.close()
            check(not thread.is_alive(), "loopback shutdown")
    finally:
        worker.close()
    return logs


def run(role, dry, history_origin=False):
    from round3.protocol import write
    source = Path(os.environ["ORIG"])/"code"
    count = verify_archive(source)
    sys.path.insert(0, str(source))
    from serve.generate_server import GenerateRequest, _hymotion_request
    from serve.hymotion_backend import HYMotionBackend
    rows, past = cases()
    r = _hymotion_request(GenerateRequest(text=rows[0]["text"], num_frames=90, use_cache=False))
    check(r["use_cache"] is False and HYMotionBackend.__name__ == "HYMotionBackend", "wrong API")
    print("ARCHIVE", BASE, count, "cases", digest(rows), flush=True)
    if dry:
        return
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "1", "reserve the offline GPU")
    if history_origin:
        check(role != "base" and (project()/"http"/role/"export-check.json").is_file(),
              "requires previous stock export")
    output = project()/("anchored" if history_origin else "http")/role
    output.mkdir(exist_ok=False, parents=True)
    write(output/"plan.json", rows)
    logs = benchmark(role, output, rows, past, source, history_origin)
    table = {}
    for n in (90, 180, 0):
        for hit in (False, True):
            group = [r for r in logs if r["hit"] == hit and (not n or r["frames"] == n)]
            check(len(group) == (40 if n else 80), "incomplete timing matrix")
            key = str(n)+("_hot" if hit else "_cold")
            table[key] = dict(n=len(group), latency_ms=np.percentile([r["ms"] for r in group],
                              [50, 95]).tolist(), text_ms=float(np.median(
                              [r["meta"]["text_encode_s"]*1000 for r in group])))
    write(output/"summary.json", dict(variant=role, base=BASE, files=count, plan=digest(rows),
          stats=table, timing=sha256(output/"timing.jsonl"), startup=sha256(output/"startup.json")))
    print("BENCHMARK_OK", role, table, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant", choices=("base", "r5_2k", "r5_4k"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--history-origin", action="store_true")
    a = p.parse_args()
    run(a.variant, a.dry_run, a.history_origin)
