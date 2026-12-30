"""Recompute round13.single on the original no-history branch of the sampler.

The history worker accepts 20 frames only. The no-history protocol routes to
stock Lite in Single.draw, not a synthetic N01. Preserve the original 16 packs.
"""
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(os.environ["M"])
RUN = Path(os.environ["RUN"])
sys.path.insert(0, str(ROOT))
for i in (1, *range(3, 14)):
    package = importlib.import_module(f"round{i}")
    assert Path(package.__file__).resolve().parent == ROOT / f"round{i}"
sys.path.pop(0)
sys.path.insert(0, str(Path.cwd()))
from round13 import single as original
from round1.codec import decode201, sha256, read_npz
from round3.metrics import geodesic
from round5.clean import digest

def bodyhash(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

@torch.no_grad()
def run():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    free = int(subprocess.check_output(
        "nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits".split()))
    assert free > 19200, free
    assert torch.cuda.device_count() == 1 and "4090" in torch.cuda.get_device_name()
    original.init()
    ref = original.ROOT / "predictions/hy"
    ctrl = original.load_json(ref / "complete.json")
    archived = Path(os.environ["O"]) / "round13_issue10_20261214/bypass/20261213"
    assert sha256(archived / "summary.json") == "4899d1db03558297af7552600ade26b4c5f9406b332965ae52db8ab4a20b3f86"
    old = original.load_json(archived / "summary.json")
    sets, past = original.datasets()
    rows = sets["primary"]
    spec = [r for r in rows if not r["prefix_id"]]
    assert digest(spec) == old["data"] and len(spec) == 160
    assert ctrl["batch"] == 10 and ctrl["manifest"] == original.PROTOCOL and ctrl["per_model"] == 760
    seed = 20261213
    print("no history", seed, digest(spec), flush=True)
    engine = original.Single(rows, seed, "episode")
    results = []
    test = RUN / "bypass"
    test.mkdir(exist_ok=True)
    try:
        base, model = original.install(engine.ad, seed)
        engine.ad = original.Controller(base)
        assert model == old["model"] and engine.b.checkpoint == ctrl["checkpoint"]
        rest = past["P01"]["rest_joints"]
        for i, (h, n, batch) in enumerate(original.bins(rows, 10)):
            if h:
                continue
            name = f"pack_{i:03}.npz"
            assert len(batch) == 10 and all(not r["prefix_id"] for r in batch)
            assert sha256(ref / name) == ctrl["files"][name]
            assert sha256(archived / name) == old["hashes"][name]
            stock, before = read_npz(ref / name), read_npz(archived / name)
            raw = engine.draw(batch, past, h, n).cpu().numpy()
            assert raw.shape == stock["base"].shape == before["result"].shape == (10,n,201)
            assert np.isfinite(raw).all()
            assert stock["ids"].tolist() == before["ids"].tolist() == [r["case_id"] for r in batch]
            with (test / name).open("wb") as f:
                np.savez(f, ids=stock["ids"], result=raw)
            for r, x, y, z in zip(batch, raw, stock["base"], before["result"]):
                hit = original.score(x, r, rest)["success"]
                pose = decode201(x, rest)["pose_mats"][:, 16:22]
                v = geodesic(pose[:-1], pose[1:]) * 30
                refrow = old["results"][r["case_id"]]
                results.append(dict(idx=len(results)+1, pack=i, frames=n, seed=r["seed"],
                    equals_stock=int(np.array_equal(x, y)), equals_r13=int(np.array_equal(x, z)),
                    max_abs=float(np.abs(x-y).max()), task=int(hit), original_task=int(refrow["success"]),
                    shoulder_peak=round(float(v[:, :2].max()), 5), elbow_peak=round(float(v[:, 2:4].max()),5),
                    wrist_peak=round(float(v[:, 4:].max()),5), stock_sha256=bodyhash(y),
                    output_sha256=bodyhash(x), r13_sha256=bodyhash(z)))
            print("pack", i, len(results), flush=True)
    finally:
        engine.ad.remove()
    out = RUN / "evidence"
    with (out / "no_history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=results[0], lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    summary = dict(n=len(results), seed=seed, model=model, batch=10, protocol=original.PROTOCOL,
                   manifest=digest(spec), checkpoint=ctrl["checkpoint"],
                   equal=sum(r["equals_stock"] for r in results),
                   equal_r13=sum(r["equals_r13"] for r in results),
                   semantic=sum(r["task"] for r in results),
                   flips=sum(r["task"] != r["original_task"] for r in results),
                   delta=max(r["max_abs"] for r in results),
                   sha256=sha256(out / "no_history.csv"))
    (out / "no_history.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary)
    assert summary["equal"] == summary["equal_r13"] == len(results) == 160
    assert summary["semantic"] == 110 and summary["delta"] == summary["flips"] == 0

if __name__ == "__main__":
    run()
