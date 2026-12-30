"""On a private loopback port only: real f993bfa HTTP /generate, then deserialize every NPY."""
from pathlib import Path
import argparse
import os
import sys

import numpy as np

from round1.codec import check, sha256, decode201
from round3.protocol import write, load_json
from round4.baselines import PROTOCOL, datasets
from round4.evidence import score
from round5.clean import project, digest
from round5.loopback import BASE, verify_archive, benchmark, cases
from round5.postcheck import counts
from round5.recheck import from_npy, mesh_stats
from round5.rig import rebase
from .config import output, SEEDS, code_id
from .text import instruction


def replay(session, url, request, role, past, dest):
    sets, _ = datasets()
    items = [r for r in sets["primary"] if r["prefix_id"]]
    by_rig = dict(native={}, normalized={})
    mesh, checks = {}, {}
    store = dest/"motions"
    store.mkdir()
    for i, r in enumerate(items):
        key = r["case_id"]
        pid, n = r["prefix_id"], r["future_frames"]
        command = dict(text=r["prompt"], num_frames=n, seed=r["seed"], prefix=pid)
        resp = request(session, url, command, past, role, hit=None, capture=True)
        m = resp["segment_meta"][0]
        check(m["history_origin"] and m["seed"] == r["seed"] and resp["text"] == [[r["prompt"]]]
              and m["adapter"] == load_json(dest/"identity.json")["adapter"], "wrong NPY identity")
        h = past[pid]
        study = h["rest_joints"]
        native, display, normalized, err = from_npy(resp, study)
        shown, _ = rebase(h["hy"], study, display)
        for name, prev, now, rig in (("native", shown, native, display),
                                     ("normalized", h["hy"], normalized, study)):
            y = np.concatenate([prev, now])
            v = score(y, r, rig)
            j = decode201(y, rig)["joints"][20:]
            v["wrist_min_m"] = float(j[:, 20:22, 1].min())
            v["wrist_low_frames"] = int((j[:, 20:22, 1].min(-1) < -.05).sum())
            by_rig[name][key] = v
        mesh[key] = dict(frames=n, task=r["condition"], fk_mm=err*1000,
                         **{k: m[k] for k in ("shift_m", "future_mesh_min_m", "past_mesh_min_m",
                              "mesh_low_1", "mesh_low_5", "mesh_low_10", "mesh_median_m")})
        path = store/(key+".npz")
        with path.open("xb") as f:
            np.savez(f, native=native, rest=display)
        checks[key] = sha256(path)
        if (i+1) % 60 == 0:
            print("NPY", role, i+1, "of", len(items), flush=True)
    check(len(checks) == 600, "missing responses")
    summary = {k: counts(items, v, 200) for k, v in by_rig.items()}
    for name, stats in summary.items():
        z = by_rig[name]
        stats["wrist"] = {kind: sum(z[r["case_id"]]["wrist_min_m"] < -.05
                         for r in items if r["condition"] == kind) for kind in ("rise", "express", "hold")}
        stats["side"] = sum(z[r["case_id"]]["continuous_success"] for r in items
                            if r["condition"] == "express" and r["action"].endswith(("_l", "_r")))
    groups = {k: mesh_stats(x for x in mesh.values() if k == "all" or x["task"] == k)
              for k in ("all", "express", "hold", "rise")}
    write(dest/"serialized.json", dict(protocol=PROTOCOL, variant=role, sha256=checks, scores=by_rig,
          mesh=mesh, stats=summary, mesh_stats=groups, fk_max_mm=max(r["fk_mm"] for r in mesh.values())))
    print("VERIFIED_NPY", role, len(checks), summary, flush=True)

def run(seed, dry, directory):
    source = Path(os.environ["ORIG"])/"code"
    count = verify_archive(source)
    sys.path.insert(0, str(source))
    from serve.generate_server import GenerateRequest, _hymotion_request
    from serve.hymotion_backend import HYMotionBackend
    from .train import weights
    rows, past = cases()
    check(rows == load_json(project()/"anchored/r5_4k/plan.json"), "different timing inputs")
    keys = [instruction(r["text"], 2) for r in rows]
    check(len({(p.order, p.text) for p in keys}) == 80, "cold-cache collisions")
    probe = _hymotion_request(GenerateRequest(text=rows[0]["text"], num_frames=90, use_cache=False))
    check(not probe["use_cache"] and HYMotionBackend.__name__ == "HYMotionBackend", "server contract")
    print("ARCHIVE", BASE, count, "cases", digest(rows), flush=True)
    if dry:
        return
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "1", "reserve GPU1")
    _, meta = weights(seed, "cpu")
    role = "r6_"+str(seed)
    root = output()/str(seed)
    check(directory.isidentifier(), "invalid trial directory")
    out = root/directory/"anchored"/role
    out.mkdir(exist_ok=False, parents=True)
    write(out/"plan.json", rows)
    write(out/"identity.json", dict(adapter=meta["sha256"], parent=meta["parent"],
        code=code_id("worker", "entry", "loopback", "graph", "text", "stages", "reach")))
    logs = benchmark(role, out, rows, past, source, True, entry=Path(__file__).with_name("entry.py"),
                     scratch=output()/"tmp", replay=replay)
    stats = {}
    for n in (90, 180, 0):
        for hit in (False, True):
            v = [r for r in logs if r["hit"] == hit and (not n or r["frames"] == n)]
            check(len(v) == (40 if n else 80), "timing matrix incomplete")
            key = str(n)+("_hot" if hit else "_cold")
            stats[key] = dict(n=len(v), latency_ms=np.percentile([r["ms"] for r in v],
                              [50,95]).tolist(), text_ms=float(np.median(
                              [r["meta"]["text_encode_s"]*1000 for r in v])))
    write(out/"summary.json", dict(variant=role, base=BASE, files=count, plan=digest(rows), stats=stats,
          timing=sha256(out/"timing.jsonl"), startup=sha256(out/"startup.json")))
    print("BENCHMARK_OK", role, stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--history-origin", action="store_true", required=True)
    p.add_argument("--trial", default="http")
    a = p.parse_args()
    run(a.seed, a.dry_run, a.trial)
