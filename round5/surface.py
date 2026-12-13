"""Decode actual NPY rotations with the original full HY mesh. No fast floor hook."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from round1.codec import check, sha256, PARENTS
from round3.protocol import load_json, write
from round4.baselines import datasets, PROTOCOL
from .clean import project
from .rig import rebase, WOOD


def region(joint):
    if joint in (7, 8, 10, 11):
        return "foot"
    if joint in (1, 2, 4, 5):
        return "leg"
    if joint >= 20:
        return "hand"
    if joint in (13, 14, 16, 17, 18, 19):
        return "arm"
    return "trunk_head"


def examine(model, clip, owner):
    # The upstream network outputs just 22 rotations. The remaining hand joints
    # keep the identity convention of the original HY body model.
    x = torch.as_tensor(clip, device=model.j_template.device, dtype=torch.float32)
    rows = []
    for part in x.split(60):
        data = model(dict(rot6d=part[:, 3:135].reshape(-1, 22, 6), trans=part[:, :3]))
        y = data["vertices"][:, :, 1]
        check(y.shape == (len(part), len(owner)), "unexpected mesh resolution")
        low, vertex = y.min(dim=1)
        rows.append(torch.stack((low, owner[vertex].float()), dim=1))
    out = torch.cat(rows).cpu().numpy()
    check(len(out) == len(x) and np.isfinite(out).all(), "bad geometry")
    y = out[:, 0]
    parts = [region(int(v)) for v in out[:, 1]]
    i = int(y.argmin())
    return dict(low_m=float(y[i]), step=i, bone=int(out[i, 1]), region=parts[i],
                below_five=int(np.sum(y < -.05)), n=len(x),
                frames_by_part=dict(Counter(k for k, v in zip(parts, y) if v < -.05)))


def summary(rows):
    group = list(rows)
    worst = min(group, key=lambda x: x["low_m"])
    points = Counter()
    for r in group:
        points.update(r["frames_by_part"])
    return dict(n=len(group), total_frames=sum(v["n"] for v in group),
                deeper=sum(v.get("drop_m", 0.) > .05 for v in group),
                newly_below=sum(v["low_m"] < -.05 <= v.get("initial_m", -np.inf) for v in group),
                low_clips=sum(v["low_m"] < -.05 for v in group),
                sustained=sum(v["below_five"] > .1*v["n"] for v in group),
                below_frames=sum(points.values()), parts=dict(points), worst=worst["id"],
                worst_part=worst["region"], min_cm=100*worst["low_m"],
                deepest_part=dict(Counter(v["region"] for v in group if v["low_m"] < -.05)),
                median_cm=float(np.median([100*v["low_m"] for v in group])))


@torch.inference_mode()
def run(mode, *, root=None):
    from hymotion.pipeline.body_model import WoodenMesh
    folder = (project() if root is None else root)/"anchored"/mode
    d = load_json(folder/"serialized.json")
    check(d["protocol"] == PROTOCOL and d["variant"] == mode and
          sha256(Path("scripts/gradio/static/assets/dump_wooden/j_template.bin")) == WOOD,
          "input identities changed")
    check(torch.cuda.device_count() == 1 and not (folder/"surface.json").exists(), "fresh GPU run required")
    torch.backends.cuda.matmul.allow_tf32 = False
    model = WoodenMesh().cuda().eval()
    rig = model.j_template.cpu().numpy()[:22]
    check(np.array_equal(model.parents.cpu().numpy()[:22], PARENTS), "wrong parent order")
    owner = model.skin_indices.gather(1, model.skin_weights.argmax(1, keepdim=True)).flatten()
    sets, past = datasets()
    initial = {}
    for k, c in past.items():
        x, _ = rebase(c["hy"], c["rest_joints"], rig)
        initial[k] = dict(id=k, **examine(model, x, owner))
    check(len(initial) == 40, "different history set")
    results, errors = {}, []
    for r in sets["primary"]:
        key, pid = r["case_id"], r["prefix_id"]
        if not pid:
            continue
        file = folder/"motions"/(key+".npz")
        check(sha256(file) == d["sha256"][key], "changed native clip")
        with np.load(file, allow_pickle=False) as a:
            check(np.array_equal(a["rest"], rig), "not the visible rig")
            shot = examine(model, a["native"], owner)
        ref = d["mesh"][key]
        errors.append(abs(shot["low_m"]-ref["future_mesh_min_m"]))
        check(errors[-1] < 2.e-5, "full vertices disagree with per-frame floor")
        h = initial[pid]["low_m"]
        results[key] = dict(**shot, id=key, kind=r["condition"], initial_m=h, drop_m=h-shot["low_m"])
        if len(results) % 100 == 0:
            print("SURFACE", mode, len(results), 1000*max(errors), flush=True)
    check(len(results) == 600 and set(results) == set(d["mesh"]), "incomplete surface audit")
    stats = {k: summary(v for v in results.values() if k == "all" or v["kind"] == k)
             for k in ("hold", "rise", "express", "all")}
    stats["history"] = summary(initial.values())
    write(folder/"surface.json", dict(results=results, historical=initial, stats=stats, variant=mode,
          error_mm=max(errors)*1000, vertices=len(owner), serialized_sha256=sha256(folder/"serialized.json")))
    print("SURFACE_OK", mode, stats["all"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("r5_4k", "r5_2k"))
    run(cli.parse_args().mode)
