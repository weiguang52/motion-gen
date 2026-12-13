"""Per-region mesh depth accounting. A low hand must not hide low feet or vice versa."""
import argparse
from pathlib import Path

import numpy as np
import torch

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round5.rig import WOOD
from .config import output, SEEDS
from .surface import root


@torch.inference_mode()
def audit(seed, device, trial):
    from hymotion.pipeline.body_model import WoodenMesh
    torch.backends.cuda.matmul.allow_tf32 = False
    base, role, hand_file = root(seed, trial)
    dest = output()/"regions"
    if trial != "http":
        check(seed and trial == "palm", "wrong trial")
        dest = dest/trial
    dest.mkdir(parents=True, exist_ok=True)
    folder = base/"anchored"/role
    mesh = load_json(folder/"surface.json")
    source = load_json(folder/"serialized.json")
    hands = load_json(hand_file)
    check(mesh["serialized_sha256"] == sha256(folder/"serialized.json")
          and mesh["variant"] == role and hands["source_sha256"] == sha256(folder/"surface.json")
          and sha256(Path("scripts/gradio/static/assets/dump_wooden/j_template.bin")) == WOOD,
          "wrong mesh input")
    model = WoodenMesh().eval().to(device)
    joint = model.skin_indices.gather(1, model.skin_weights.argmax(1, keepdim=True)).flatten()
    groups = [torch.where(m)[0] for m in ((joint >= 20),
              (joint == 7) | (joint == 8) | (joint == 10) | (joint == 11))]
    frames, items = {}, {}
    for key, digest in sorted(source["sha256"].items()):
        path = folder/"motions"/(key+".npz")
        check(sha256(path) == digest, "damaged motion")
        with np.load(path, allow_pickle=False) as a:
            x = torch.tensor(a["native"], device=device, dtype=torch.float32)
        lows = []
        for u in x.split(48):
            y = model(dict(rot6d=u[:, 3:135].reshape(-1,22,6), trans=u[:, :3]))["vertices"][..., 1]
            lows.append(torch.stack([y[:, g].amin(1) for g in groups], -1))
        v = torch.cat(lows).cpu().numpy()
        check(np.isfinite(v).all() and abs(float(v[:,0].min())-hands["items"][key]["minimum"]) < 2.e-5,
              "hand depth mismatch")
        frames[key] = v
        hand, feet = (v < -.05).T
        items[key] = dict(kind=mesh["results"][key]["kind"], n=len(v),
            hands=int(hand.sum()), feet=int(feet.sum()), both=int((feet & hand).sum()),
            any_low=int((hand | feet).sum()), foot_min_cm=float(v[:, 1].min()*100))
        if len(items) % 100 == 0:
            print(role, len(items))
    stats = {}
    for name in ("all", "express", "hold", "rise"):
        group = [v for v in items.values() if name == "all" or v["kind"] == name]
        stats[name] = {k: sum(v[k] for v in group) for k in ("n", "hands", "feet", "both", "any_low")}
        stats[name]["foot_clips"] = sum(v["feet"]>0 for v in group)
        stats[name]["hand_clips"] = sum(v["hands"]>0 for v in group)
        check(abs(stats[name]["any_low"] - mesh["stats"][name]["below_frames"]) <= 1,
              "region accounting mismatch")
    check(len(items) == 600 and stats["all"]["n"] == 81000, "wrong sample count")
    target = dest/(role+".npz")
    with target.open("xb") as f:
        np.savez(f, **frames)
    write(dest/(role+".json"), dict(variant=role, source=sha256(folder/"surface.json"),
                                   sha256=sha256(target), stats=stats, cases=items))
    print("REGIONS", role, stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(0,*SEEDS), required=True)
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    p.add_argument("--trial", choices=("http","palm"), default="http")
    args = p.parse_args()
    audit(args.seed, args.device, args.trial)
