"""One untouched research worker per process. All tasks are loopback HTTP /generate calls."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

from round1.codec import check, decode201, sha256, read_npz
from round3.protocol import load_json, write
from round5.clean import digest
from round5.loopback import benchmark, verify_archive, BASE
from round5.recheck import from_npy
from round5.rig import rebase
from round6.text import parse as old_parse
from round7.field import parse
from round9.bridge import fingerprint
from round11.binding import lock
from .paths import root, code, previous, role_dir, BASELINE, ROLES
from .histories import rigs, read
from .plan import load


def runtime(role):
    key, seed = role.split("_")
    spec = lock()
    check(spec["stage"] == "b18" and spec["training_steps"] == 0, "not the R11 candidate")
    top = Path(__file__).resolve().parents[1]
    src = Path(os.environ["ORIG"])/"code"
    n = verify_archive(src)
    trees = [p.name for p in top.glob("round[0-9]*") if p.is_dir() and p.name[5:].isdigit()
             and int(p.name[5:]) <= 11]
    subprocess.run(["git", "diff", "--exit-code", "--quiet", BASELINE, "--", "serve", *trees],
                   check=True, cwd=top)
    if key == "r11":
        from round10.binding import verified
        _, model = verified(int(seed), "cpu")
        check(model["sha256"] == spec["models"][seed], "wrong R11 model")
        entry = top/"round11/entry.py"
        os.environ["R8_FUSE"] = "1"
    else:
        # Same archived R6 PalmGraph and parser as R7-R11 comparisons.
        from round6.train import weights
        _, model = weights(int(seed), "cpu")
        entry = top/"round7/entry.py"
        os.environ.pop("R8_FUSE", None)
    identity = dict(role=role, adapter=model["sha256"], entry=sha256(entry),
                    slots=200 if key == "r11" else 360, research=BASELINE, training_steps=0,
                    plan=sha256(root()/"plan.json"), base=BASE, archived=n,
                    selection=sha256(previous()/"selection.json"),
                    method=code("histories", "plan", "capture", "paths", "metrics"))
    return identity, src, entry


def route(role, text, history, rig):
    labels = (old_parse if role.startswith("r6_") else parse)(text, decode201(history, rig)["joints"])
    return dict(state=int(labels.state), intent=int(labels.kind), effective=labels.text)


def confirmed(meta, row, labels, identity):
    check(meta["history_origin"] and meta["seed"] == row["seed"] and
          meta["adapter"] == identity["adapter"] and meta["prefix_frames"] == 20 and
          meta["intent"] == labels["intent"] and meta["guidance_scale"] == 5. and
          meta["dtype"] == "fp32" and not meta["response_cache"] and
          meta["sampling_steps"] == meta["model_forward_calls"] == meta["graph_replays"] == 16,
          "wrong worker or parsed instruction")


def replay(session, url, request, role, past, dest):
    rows = load()["rows"]
    study, wooden = rigs()
    identity = load_json(dest/"identity.json")
    log = {}
    motions = dest/"motions"
    motions.mkdir()
    prev, prev_id, prev_chain = None, None, None
    for i, r in enumerate(rows):
        cid, pid = r["case_id"], r["prefix"]
        if r["turn"] == 1:
            hist = past[pid]["hy"]
            prev_id = None
        else:
            check(prev_chain == r["chain"] and prev_id == r["chain"]+"-"+str(r["turn"]-1),
                  "broken chain")
            hist = prev
        check(hist.shape == (20, 201) and np.isfinite(hist).all(), "unexpected history")
        labels = route(role, r["text"], hist, study)
        row = dict(text=r["text"], num_frames=r["n"], seed=r["seed"], prefix=pid)
        tic = perf_counter()
        d = request(session, url, row, {pid: {"hy": hist}}, role, hit=None, capture=True)
        client_ms = (perf_counter()-tic)*1000.
        m = d["segment_meta"][0]
        check(d["text"] == [[r["text"]]] and len(d["segment_meta"]) == 1, "wrong prompt")
        confirmed(m, r, labels, identity)
        x, display, normalized, err = from_npy(d, study)
        check(np.array_equal(display, wooden) and x.shape == (r["n"], 201), "wrong NPY rig")
        prev = normalized[-20:].copy()
        original = rebase(hist, study, wooden)[0]
        check(cid.isascii() and Path(cid).name == cid and cid not in log, "bad key")
        path = motions/(cid+".npz")
        with path.open("xb") as f:
            np.savez(f, native=x, rest=wooden, past=original, history=hist,
                     joints=d["motion"][0].transpose(2, 0, 1))
        audit = dict(sha=sha256(path), input=fingerprint(hist), output=fingerprint(prev), prev=prev_id,
                     route=labels, meta=m, fk_mm=err*1000., ms_with_unpack=client_ms)
        if prev_id:
            check(log[prev_id]["output"] == audit["input"], "teacher forcing")
        log[cid] = audit
        prev_chain, prev_id = r["chain"], cid
        if (i+1) % 64 == 0:
            print("REPLAY", role, i+1, len(rows), flush=True)
    check(len(log) == len(rows), "incomplete replay")
    write(dest/"responses.json", dict(identity=identity, rows=log))
    print("REPLAY_COMPLETE", role, len(log), flush=True)


def run(role, restart=False, dry=False):
    identity, src, entry = runtime(role)
    sys.path.insert(0, str(src))
    from serve.generate_server import GenerateRequest, _hymotion_request
    import serve.hymotion_backend
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "1", "research GPU only")
    probe = _hymotion_request(GenerateRequest(text="A person stands.", num_frames=180, use_cache=False))
    check(probe["num_frames"] == 180 and not probe["use_cache"], "contract drift")
    plan = load()
    _, data = read()
    traffic = plan["traffic"]
    past = {pid: dict(hy=value) for pid, value in data.items()}
    # The shared wrapper warms up under these two legacy aliases. Neither is an evaluation ID.
    past.update(P01=past["S01"], P11=past["S02"])
    print("PROBE", role, identity["adapter"], plan["sha256"], flush=True)
    if dry:
        return
    out = role_dir(role, restart)
    out.mkdir(parents=True)
    write(out/"identity.json", identity)
    scratch = root()/"tmp"/"compiled"
    scratch.mkdir(exist_ok=True)
    logs = benchmark(role, out, traffic, past, src, True, entry=entry, scratch=scratch,
                     replay=(lambda *args: None) if restart else replay)
    ready = load_json(out/"startup.json")
    check(ready["profile_launches"] == 16 and "4090" in ready["device"] and
          len(ready["probes"]) == (7 if role.startswith("r11_") else 4) and len(logs) == 160,
          "noncanonical runtime")
    write(out/"complete.json", dict(identity=sha256(out/"identity.json"), traffic=digest(traffic),
          startup=sha256(out/"startup.json"), timing=sha256(out/"timing.jsonl"),
          responses=None if restart else sha256(out/"responses.json")))
    print("HTTP_COMPLETE", role, "restart" if restart else "first", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ROLES)
    p.add_argument("--restart", action="store_true")
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    run(a.role, a.restart, a.dry)
