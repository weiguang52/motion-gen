"""Use the exact archived inputs for paired stance tests, including real later-round tails."""
import argparse
from pathlib import Path
import sys
import numpy as np
import requests
from round1.codec import check, sha256
from round3.protocol import write
from round5.loopback import connection, service, request
from round5.recheck import from_npy
from round9.bridge import fingerprint
from round12.capture import runtime
from round12.audit import motion, verified
from round12.histories import rigs
from round12.plan import load
from .paths import root, SEEDS, code

OPTIONS = ("original", "no_lean", "unpin", "native_upper")


def selection():
    chosen = []
    for r in load()["rows"]:
        i = int(r["prefix"][1:])-1
        if r["phase"] == "single":
            _, a, d = r["chain"].split("_")
            # Two single and two triple tasks per origin, stratified by family.
            if (int(a), int(d)) in ((i % 10, i % 2), (10+i % 12, 1-i % 2)):
                chosen.append(r)
        if r["phase"] == "multi" and r["series"] % 4 == i % 4:
            chosen.append(r)
    check(len(chosen) == 128, "changed sampling")
    return chosen


def collect(seed):
    role = f"r11_{seed}"
    identity, src, _ = runtime(role)
    sys.path.insert(0, str(src))
    import serve.hymotion_backend
    out = root()/"probe"/role
    formal, data = verified(role)
    study, display = rigs()
    check(data["identity"] == identity, "parent mismatch")
    out.mkdir(parents=True)
    scratch = root()/"tmp"/"probe"
    scratch.mkdir(exist_ok=True)
    worker, hello = connection(role, out, src, True, entry=Path(__file__).with_name("probe_entry.py"),
                               scratch=scratch)
    records = {}
    try:
        check(hello["profile_launches"] == 16 and len(hello["probes"]) == 7, "bad capture")
        server, thread, sock = service(worker, role)
        try:
            url = "http://127.0.0.1:"+str(sock.getsockname()[1])+"/generate"
            with requests.Session() as client:
                client.trust_env = False
                for j, r in enumerate(selection()):
                    key, pid = r["case_id"], r["prefix"]
                    base = data["rows"][key]
                    z = motion(formal, key, base)
                    history = z["history"]
                    check(base["route"]["state"] == 1 and fingerprint(history) == base["input"], "input")
                    row = dict(text=r["text"], prefix=pid, num_frames=r["n"], seed=r["seed"])
                    observed = {}
                    for arm in OPTIONS:
                        d = request(client, url, row, {pid: dict(hy=history)}, role, hit=None, capture=True)
                        x, rig, _, _ = from_npy(d, study)
                        check(np.array_equal(display, rig) and d["text"] == [[r["text"]]], "rig or text")
                        observed[arm] = x
                    diff = float(abs(observed["original"]-z["native"]).max())
                    check(diff < 5.e-4, "baseline capture drift "+str(diff))
                    path = out/(key+".npz")
                    with path.open("xb") as f:
                        np.savez(f, **observed)
                    records[key] = dict(sha=sha256(path), input=base["input"], delta=diff)
                    if (j+1) % 16 == 0:
                        print("PAIRED", seed, j+1, max(x["delta"] for x in records.values()), flush=True)
        finally:
            server.should_exit = True
            thread.join(15)
            sock.close()
            check(not thread.is_alive(), "worker shutdown")
    finally:
        worker.close()
    write(out/"complete.json", dict(rows=records, identity=identity,
          code=code("probe", "probe_entry", "probe_worker"), baseline=sha256(formal/"responses.json")))
    print("STANCE_PROBE_OK", seed, len(records)*len(OPTIONS))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", choices=SEEDS, type=int)
    collect(p.parse_args().seed)
