"""Offline causal check, excluded from every formal count, timing and clip choice."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import requests

from round1.codec import check, sha256
from round3.intent import EXPRESS, CHANGE
from round3.protocol import write, load_json
from round5.loopback import connection, service, request
from round5.recheck import from_npy
from round9.bridge import fingerprint
from .capture import runtime
from .audit import motion, verified
from .histories import read, rigs
from .paths import root, role_dir, code, SEEDS
from .plan import load


def treatment(i):
    return (EXPRESS, CHANGE)[(i % 2) ^ ((i//2) % 2)]


def check_trace(row, i, nominal):
    check(row["index"] == i and row["original"] == nominal and row["state"] == 1 and
          row["forced"] == treatment(i) and row["unchanged_text"], "unpaired routing experiment")
    check(row["stand"] == row["b18"] == (row["forced"] == EXPRESS)
          and not any(row[k] for k in ("heading", "floor_release", "floor_express", "floor_quiet")),
          "unexpected graph controls")


def run(seed):
    role = "r11_"+str(seed)
    identity, src, _ = runtime(role)
    sys.path.insert(0, str(src))
    import serve.hymotion_backend
    out = root()/"intervention"/role
    formal, d = verified(role)
    check(d["identity"] == identity, "candidate mismatch")
    samples = [r for r in load()["rows"] if r["phase"] == "down"]
    check(len(samples) == 256, "expected every descent")
    _, histories = read()
    rig, display = rigs()
    out.mkdir(parents=True)
    worker, hello = connection(role, out, src, True, entry=Path(__file__).with_name("entry.py"),
                               scratch=root()/"tmp"/"compiled")
    records = {}
    try:
        check(hello["profile_launches"] == 16 and len(hello["probes"]) == 7, "bad diagnostic graph")
        server, thread, sock = service(worker, role)
        try:
            url = "http://127.0.0.1:"+str(sock.getsockname()[1])+"/generate"
            with requests.Session() as client:
                client.trust_env = False
                for index, r in enumerate(samples):
                    cid, pid = r["case_id"], r["prefix"]
                    nominal = d["rows"][cid]
                    z = motion(formal, cid, nominal)
                    check(nominal["input"] == fingerprint(histories[pid]), "wrong stand")
                    row = dict(text=r["text"], prefix=pid, num_frames=r["n"], seed=r["seed"])
                    for i in (index*2, index*2+1):
                        resp = request(client, url, row, {pid: dict(hy=histories[pid])},
                                       role, hit=None, capture=True)
                        m = resp["segment_meta"][0]
                        check(m["history_origin"] and m["adapter"] == identity["adapter"] and
                              m["intent"] == treatment(i) and m["seed"] == r["seed"] and
                              resp["text"] == [[r["text"]]] and not m["response_cache"],
                              "diagnostic request drift")
                        x, rig_out, _, _ = from_npy(resp, rig)
                        check(np.array_equal(rig_out, display), "wrong display")
                        raw = out/f"raw_{i:04d}.npy"
                        y = np.load(raw, allow_pickle=False)
                        check(y.shape == x.shape and np.isfinite(y).all(), "missing predecode")
                        if m["intent"] == nominal["route"]["intent"]:
                            check(np.array_equal(z["native"], x), "nominal branch differs")
                        p = out/f"response_{i:04d}.npy"
                        with p.open("xb") as f:
                            np.save(f, x, allow_pickle=False)
                        records[str(i)] = dict(cid=cid, sha=sha256(p), raw=sha256(raw),
                            base=nominal["route"]["intent"], forced=treatment(i),
                            input=nominal["input"], mesh=m["future_mesh_min_m"], shift=m["shift_m"])
                    if (index+1) % 32 == 0:
                        print("PAIRS", role, index+1, flush=True)
        finally:
            server.should_exit = True
            thread.join(12)
            sock.close()
            check(not thread.is_alive(), "loopback shutdown")
    finally:
        worker.close()
    trace = out/"trace.jsonl"
    lines = [json.loads(t) for t in trace.read_text().splitlines()]
    check(len(records) == len(lines) == 512, "incomplete crossover")
    for i, r in enumerate(lines):
        check_trace(r, i, records[str(i)]["base"])
    write(out/"complete.json", dict(rows=records, trace=sha256(trace), role=role,
          formal=sha256(formal/"responses.json"), code=code("entry", "trace", "intervene")))
    print("MECHANISM_COMPLETE", role, len(lines), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("seed", type=int, choices=SEEDS)
    run(p.parse_args().seed)
