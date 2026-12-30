"""Compare two isolated CUDA Graph policies on the same history, text, duration and noise."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
import requests

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round4.baselines import datasets
from round5.loopback import connection, service, request, verify_archive
from round5.recheck import from_npy
from round5.stress import event
from .checks import supplemental
from .config import SEEDS, output, code_id
from .text import instruction


def pairs():
    _, past = datasets()
    more, other = supplemental()
    past.update(other)
    items = [r for r in more["extra"] if r["probe"] in
             ("wave_first", "rise_first", "no_left", "no_right", "no_rise")]
    plans = []
    for r in items:
        plans.append((r["probe"],r))
    # Keep extra histories separate from the frozen 20 order tests.
    for pid in ("P01", "P08", "P15", "P30"):
        for s in (11, 37, 83, 127, 211):
            for name, caption in (
                ("more", "A person waves with their right hand, then stands up and stays upright."),
                ("rewrite", "A person waves their right hand, then gets to their feet.")):
                plans.append((name, dict(case_id=f"{pid}-{name}-{s}", prefix_id=pid, prompt=caption,
                              probe="wave_first", condition="rise", action="stand",
                              future_frames=180, seed=s)))
    check(len(plans) == 90 and all(row["future_frames"] == 180 for _,row in plans), "wrong cases")
    return plans, past


def measure(seed, source):
    role = "paired_"+str(seed)
    plans, past = pairs()
    dest = output()/"phase"/role
    dest.mkdir(exist_ok=False, parents=True)
    folders = {p:dest.parent/(p+"_"+str(seed)) for p in ("normal","quarter")}
    for path in folders.values():
        path.mkdir()
        write(path/"plan.json",plans)
    worker, startup = connection(role, dest, source, True, entry=Path(__file__).with_name("phase_entry.py"),
                                 scratch=output()/"tmp")
    data = {p:{} for p in folders}
    try:
        write(dest/"startup.json", startup)
        server, thread, sock = service(worker, role)
        try:
            url = "http://127.0.0.1:"+str(sock.getsockname()[1])+"/generate"
            with requests.Session() as session:
                session.trust_env = False
                for index, (label, row) in enumerate(plans, 1):
                    key = row["case_id"]
                    h = past[row["prefix_id"]]
                    packet = dict(prefix=row["prefix_id"], seed=row["seed"], text=row["prompt"], num_frames=180)
                    for policy, dest in folders.items():
                        start = time.perf_counter()
                        resp = request(session, url, packet, past, role, None, capture=True)
                        ms = 1000.*(time.perf_counter()-start)
                        meta = resp["segment_meta"][0]
                        check(meta["history_origin"] and meta["adapter"] ==
                              load_json(output()/str(seed)/"verified.json")["sha256"], "wrong source")
                        _, _, y, _ = from_npy(resp, h["rest_joints"])
                        p = dest/f"raw_{index:03}.npy"
                        x = np.load(p, allow_pickle=False)
                        with (dest/(key+".npy")).open("xb") as file:
                            np.save(file, y, allow_pickle=False)
                        def observe(value):
                            return event(np.concatenate([h["hy"],value]),row,h)
                        data[policy][key] = dict(label=label, raw=observe(x), npy=observe(y),
                                   shifted=instruction(row["prompt"],2).order < 0,
                                   raw_id=index, raw_sha256=sha256(p), npy_sha256=sha256(dest/(key+".npy")),
                                   ms=ms, hit=meta["text_cache_hit"])
        finally:
            server.should_exit = True
            thread.join(10)
            sock.close()
    finally:
        worker.close()
    for policy, folder in folders.items():
        report(seed,policy,folder,plans,data[policy])
    return data


def report(seed,policy,dest,plans,results):
    check(len(results)==len(plans), "missing requests")
    summary = {}
    for label in sorted({g for g, _ in plans}):
        group = [z for z in results.values() if z["label"] == label]
        summary[label] = {"n":len(group)}
        for k in ("raw", "npy"):
            summary[label][k] = dict(passed=sum(z[k]["joint_decision"] for z in group),
                    over740=sum(z[k]["angular_peak"] > 740 for z in group),
                    seam=sum(z[k]["seam_ok"] for z in group), warning=sum(z[k]["warning"] for z in group))
    write(dest/"result.json", dict(cases=results, summary=summary, policy=policy, seed=seed,
          code=code_id("phase_check","phase_entry","probe"), plan=sha256(dest/"plan.json")))
    print(policy,seed,{k:[x["raw"]["passed"],x["npy"]["passed"],x["raw"]["over740"]]
                for k,x in summary.items()},flush=True)


def run(seed):
    base = Path(os.environ["ORIG"])/"code"
    verify_archive(base)
    sys.path.insert(0,str(base))
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "1" and
          load_json(output()/str(seed)/"decision.json")["passed"],"unverified candidate")
    data = measure(seed,base)
    same = [k for k,v in data["normal"].items() if not v["shifted"]]
    check(len(same)==40 and all(data["normal"][k][field] == data["quarter"][k][field]
           for k in same for field in ("raw_sha256","npy_sha256")), "unrelated requests changed")
    print("PHASE_MATCH",seed,len(same))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    run(cli.parse_args().seed)
