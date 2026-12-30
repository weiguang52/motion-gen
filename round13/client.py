"""Private loopback measurements. One request, one sampled trajectory, no response cache."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np
import requests

from round1.codec import check, decode201, sha256
from round3.protocol import write, load_json
from round5.loopback import connection, request, service
from round5.recheck import from_npy
from round5.rig import rebase
from round9.bridge import fingerprint
from round12.capture import runtime as original_runtime, confirmed
from round12.histories import rigs
from .paths import root, prior, ROLES, BASELINE, PARENT_RELEASE, code
from .route import parse


def recipe():
    return code("paths", "worker", "entry", "body", "balance", "route", "transfer", "field", "client")


def runtime(role):
    check(role in ROLES and os.environ["CUDA_VISIBLE_DEVICES"]=="1", "research GPU only")
    check(sha256(prior()/"release.sha256") == PARENT_RELEASE, "different baseline measurements")
    base, src, _ = original_runtime(role.replace("r13_", "r11_"))
    entry = Path(__file__).with_name("entry.py")
    subprocess.run(["git", "diff", "--exit-code", "--quiet", BASELINE, "--", "round12"],
                   check=True, cwd=entry.parents[1])
    check(base["slots"] == 200 and base["training_steps"] == 0, "prior changed")
    identity = dict(base, parent=base["role"], role=role, research=BASELINE,
                    entry=sha256(entry), controller=recipe())
    return identity, src, entry


def setup(src):
    sys.path.insert(0, str(src))
    from serve.generate_server import GenerateRequest, _hymotion_request
    import serve.hymotion_backend
    probe = _hymotion_request(GenerateRequest(text="A person stands.", num_frames=75, use_cache=False))
    check(probe["num_frames"]==75 and not probe["use_cache"], "unexpected service")
    scratch = root()/"tmp"/"compiled"
    scratch.mkdir(exist_ok=True)
    return scratch


@contextmanager
def session(role, out, src, entry, *, trace=False):
    scratch = setup(src)
    if trace:
        os.environ["R13_TRACE"] = "1"
    else:
        os.environ.pop("R13_TRACE", None)
    try:
        worker, hello = connection(role, out, src, True, entry=entry, scratch=scratch)
    finally:
        os.environ.pop("R13_TRACE", None)
    try:
        check(hello["profile_launches"]==16 and len(hello["probes"])==7, "unverified worker")
        write(out/"startup.json", hello)
        server, thread, sock = service(worker, role)
        try:
            url = "http://127.0.0.1:"+str(sock.getsockname()[1])+"/generate"
            with requests.Session() as client:
                client.trust_env = False
                yield client, url, request
        finally:
            server.should_exit = True
            thread.join(15)
            sock.close()
            check(not thread.is_alive(), "worker shutdown")
    finally:
        worker.close()


def labels(text, history, rig):
    p = parse(text, decode201(history, rig)["joints"])
    return dict(state=int(p.state), intent=int(p.kind), effective=p.text, target=p.target,
                direction=p.direction, repeat=p.redundant)


def check_route(m, r, route, identity):
    confirmed(m, r, route, identity)
    check((m["support_from"], m["support_to"], m["transfer"], m["redundant"]) ==
          (route["state"], route["target"], route["direction"], route["repeat"]), "route drift")


def invoke(conn, role, identity, row, hist, study, wooden):
    client, url, send = conn
    pid = row["prefix"]
    check(hist.shape==(20, 201) and np.isfinite(hist).all(), "unexpected history")
    route = labels(row["text"], hist, study)
    packet = dict(text=row["text"], num_frames=row["n"], seed=row["seed"], prefix=pid)
    tic = perf_counter()
    d = send(client, url, packet, {pid: {"hy": hist}}, role, hit=None, capture=True)
    client_ms = (perf_counter()-tic)*1000.
    check(d["text"] == [[row["text"]]] and len(d["segment_meta"]) == 1, "wrong prompt")
    m = d["segment_meta"][0]
    check_route(m, row, route, identity)
    x, display, normalized, err = from_npy(d, study)
    check(np.array_equal(display, wooden) and x.shape==(row["n"], 201), "wrong rig")
    prev = normalized[-20:].copy()
    z = dict(native=x, rest=wooden, past=rebase(hist, study, wooden)[0], history=hist,
             joints=d["motion"][0].transpose(2, 0, 1))
    audit = dict(input=fingerprint(hist), output=fingerprint(prev), route=route, meta=m,
                 fk_mm=err*1000., ms_with_unpack=client_ms)
    return prev, audit, z


def capture(conn, role, dest, rows, origins, identity, step=64):
    study, display = rigs()
    motions = dest/"motions"
    motions.mkdir()
    log = {}
    previous = prev_id = None
    for i, row in enumerate(rows):
        key = row["case_id"]
        if row["turn"] == 1:
            hist = origins[row["prefix"]]
            prev_id = None
        else:
            check(prev_id == row["chain"]+"-"+str(row["turn"]-1), "broken chain")
            hist = previous
        check(Path(key).name==key and key.isascii() and key not in log, "bad key")
        previous, m, z = invoke(conn, role, identity, row, hist, study, display)
        if prev_id:
            check(log[prev_id]["output"]==m["input"], "teacher forcing")
        path = motions/(key+".npz")
        with path.open("xb") as f:
            np.savez(f, **z)
        log[key] = dict(m, prev=prev_id, sha=sha256(path))
        prev_id = key
        if (i+1) % step == 0:
            print("REPLAY", role, i+1, len(rows), flush=True)
    check(len(log)==len(rows), "incomplete replay")
    write(dest/"responses.json", dict(identity=identity, rows=log))
    print("REPLAY_COMPLETE", role, len(log), flush=True)
