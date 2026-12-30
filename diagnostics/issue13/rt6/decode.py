"""Replay unchanged native HY decoding on each paired denormalized no-history sample."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

from metrics import peaks

RUN=Path(os.environ["RUN"])
src=Path(os.environ["ORIG"])/"code"/"serve"
sys.path.insert(0,str(src))
from hymotion.utils.loaders import load_object
from hymotion_batching import install_mesh_batching
from hymotion_export import export_chunk, validate_checkpoint_keys
from hymotion_fastfloor import install_floor_minimum
from hymotion_gpu_post import install_gpu_smoothing, export_geometry

def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def sha(f):
    with f.open("rb") as fp:
        h=hashlib.sha256()
        for block in iter(lambda:fp.read(1<<20),b""):
            h.update(block)
        return h.hexdigest()

@torch.no_grad()
def audit(device):
    # No prompting or resampling. Skip the text encoder because the 201D motion is fixed.
    if device.type=="cuda":
        assert os.environ["CUDA_VISIBLE_DEVICES"]=="0" and torch.cuda.device_count()==1
        assert "4090" in torch.cuda.get_device_name()
    model=Path(os.environ["HYC"])
    meta=json.loads((RUN/"evidence/no_history.json").read_text())
    assert sha(model/"latest.ckpt")==meta["checkpoint"]
    cfg=yaml.safe_load((model/"config.yml").read_text())
    pipe=load_object(cfg["train_pipeline"],cfg["train_pipeline_args"],
                     network_module=cfg["network_module"],network_module_args=cfg["network_module_args"])
    params=torch.load(model/"latest.ckpt",map_location="cpu",weights_only=True,mmap=True)
    keys=pipe.load_state_dict(params["model_state_dict"],strict=False)
    validate_checkpoint_keys(keys.missing_keys,keys.unexpected_keys)
    del params
    pipe.eval().requires_grad_(False).to(device)
    install_mesh_batching(pipe.body_model,120)
    install_floor_minimum(pipe.body_model,120)
    install_gpu_smoothing(pipe)
    rest=pipe.body_model.j_template.detach().cpu().numpy()
    parents=pipe.body_model.parents.detach().cpu().numpy()
    ref=RUN/"evidence/no_history.csv"
    assert sha(ref)==meta["sha256"]
    with ref.open(newline="") as f:
        records=list(csv.DictReader(f))
    assert len(records)==160
    rows=[]
    for i,r in enumerate(records):
        with np.load(RUN/"bypass"/("pack_%03d.npz"%int(r["pack"])),allow_pickle=False) as data:
            x=data["result"][i%10].copy()
        assert x.shape==(int(r["frames"]),201)
        assert digest(x)==r["output_sha256"]==r["stock_sha256"]==r["r13_sha256"]
        # The batch protocol has already applied mean/std. Do not normalize twice.
        out=pipe._decode_o6dp(torch.as_tensor(x[None],device=device),num_joints=22,rel_trans=False,
                               should_apply_smooothing=True)
        six,trans=out["rot6d"][0].numpy(),out["transl"][0].numpy()
        geo=export_geometry(six,trans,rest,parents,device)
        exported=export_chunk(six,trans,rest,parents,"",{},as_arrays=True,precomputed_geometry=geo)
        mat=exported["local_rot_mats"]
        assert exported["fps"]==30 and mat.shape==(len(x),22,3,3)
        assert np.array_equal(mat[:,20],exported["left_wrist_rot_mats"])
        assert np.array_equal(mat[:,21],exported["right_wrist_rot_mats"])
        assert np.isfinite(exported["motion"]).all()
        assert np.abs(mat @ mat.transpose(0,1,3,2) - np.eye(3)).max()<1.e-4
        v=peaks(mat)
        rows.append(dict(idx=i+1,frames=len(x),seed=int(r["seed"]),out_frame=v["peak_frame"]+1,
            peak_joint=v["peak_joint"],over_steps=v["over_steps"],shoulder=v["shoulder_peak"],
            elbow=v["elbow_peak"],wrist=v["wrist_peak"],rot_sha256=digest(mat),
            raw_sha256=digest(x),device=device.type))
    dst=RUN/("evidence" if device.type=="cuda" else "check")
    with (dst/"decoded.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(device, "replayed", len(rows), "maxima",*[max(r[k] for r in rows) for k in ("shoulder","elbow","wrist")])
    raw_ids=[i for i,r in enumerate(records) if float(r["wrist_peak"])>1000]
    print("raw exceptions and unchanged decoder",[(i+1,records[i]["seed"],records[i]["wrist_peak"],rows[i]["wrist"]) for i in raw_ids])
    print("decoded with over-limit intervals",sum(r["over_steps"]>0 for r in rows))
    if device.type=="cuda" and (RUN/"check/decoded.csv").is_file():
        with (RUN/"check/decoded.csv").open() as f:
            cpu=list(csv.DictReader(f))
        assert len(cpu)==len(rows)
        assert all(c["raw_sha256"]==g["raw_sha256"] for c,g in zip(cpu,rows))
        print("max CPU vs CUDA difference, deg/s",max(abs(float(c[k])-g[k])
              for c,g in zip(cpu,rows) for k in ("shoulder","elbow","wrist")))
    assert not any(r["over_steps"] for r in rows)

if __name__=="__main__":
    audit(torch.device("cpu" if "--cpu" in sys.argv else "cuda:0"))
