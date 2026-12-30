"""Full original HY LBS reconstruction, auditing both hand extrema and the global minimum."""
import argparse
from collections import defaultdict

import numpy as np
import torch

from round1.codec import check, sha256, decode201
from round3.protocol import load_json, write, PACK
from round4.baselines import datasets
from round5.clean import project
from round5.rig import rebase
from round5.surface import run as full_surface
from .config import output, SEEDS


def root(seed, trial):
    if seed == 0:
        return project(), "r5_4k", output()/"r5_hand.json"
    check(trial.isidentifier(), "invalid folder")
    storage = output()/str(seed)/trial
    return storage, "r6_"+str(seed), storage/"hands.json"


@torch.no_grad()
def run(seed, trial):
    from hymotion.pipeline.body_model import WoodenMesh
    storage, role, result = root(seed, trial)
    check(not result.exists(), "existing measurements")
    folder = storage/"anchored"/role
    if seed and not (folder/"surface.json").exists():
        full_surface(role, root=storage)
    measured = load_json(folder/"surface.json")
    source = load_json(folder/"serialized.json")
    check(measured["serialized_sha256"] == sha256(folder/"serialized.json")
          and measured["variant"] == role, "wrong surface identity")
    model = WoodenMesh().cuda().eval()
    owner = model.skin_indices.gather(1, model.skin_weights.argmax(1, keepdim=True)).flatten()
    left = (owner == 20) | ((owner >= 22) & (owner < 37))
    right = (owner == 21) | (owner >= 37)
    ids = torch.stack([torch.where(mask)[0] for mask in (left, right)])
    check(ids.shape == (2,2299), "hand mesh topology changed")
    sets, past = datasets()
    study = np.load(PACK/"rest.npy", allow_pickle=False)
    metrics = {}
    for r in sets["primary"]:
        k, pid = r["case_id"], r["prefix_id"]
        if not pid:
            continue
        f = folder/"motions"/(k+".npz")
        check(sha256(f) == source["sha256"][k], "changed NPY capture")
        with np.load(f, allow_pickle=False) as a:
            native, visible = a["native"], a["rest"]
        j = decode201(native, visible)["joints"]
        norm = rebase(native, visible, study)[1]
        x = torch.as_tensor(native, device="cuda", dtype=torch.float32)
        yy = []
        for u in x.split(60):
            v = model(dict(rot6d=u[:, 3:135].reshape(-1,22,6), trans=u[:, :3]))["vertices"]
            yy.append(torch.stack([v[:, :, 1].amin(-1), *(v[:, ids[a], 1].amin(-1) for a in (0,1))], -1))
        low = torch.cat(yy).cpu().numpy()
        check(np.isfinite(low).all() and abs(low[:, 0].min()-measured["results"][k]["low_m"]) < .00002,
              "mismatched full mesh")
        # Report any hand below threshold even if a foot is deeper.
        palm = low[:, 1:].min(1)
        touch = (low[:, 1:] >= -.05) & (low[:, 1:] <= .03)
        n = len(j)
        clear = (low[:, 1:] > .08).all(1)
        metrics[k] = dict(kind=r["condition"], n=n, low=int((palm < -.05).sum()),
            contact=int(touch.any(1).sum()), minimum=float(palm.min()),
            release=bool(touch[:n//2].any() and clear[-12:].all()),
            wrist=float(j[:, 20:, 1].min()), study=float(norm[:, 20:, 1].min()),
            wrist_low=int((j[:, 20:, 1].min(1)<-.05).sum()),
            knee_min=float(j[:, 4:6, 1].min()), hip_min=float(j[:, 0, 1].min()))
    check(len(metrics) == 600, "incomplete hand audit")
    table = {}
    for key in ("express","rise","hold","all"):
        items = [v for v in metrics.values() if key == "all" or key == v["kind"]]
        table[key] = dict(n=len(items), frames=sum(v["n"] for v in items),
            low=sum(v["low"] for v in items), raw_contact=sum(v["contact"] for v in items),
            contact_unload=sum(v["release"] for v in items), wrist=sum(v["wrist"] < -.05 for v in items),
            study=sum(v["study"] < -.05 for v in items), wrist_frames=sum(v["wrist_low"] for v in items),
            knee_below=sum(v["knee_min"]<0 for v in items), hip_below=sum(v["hip_min"]<0 for v in items))
    write(result,dict(role=role, source_sha256=sha256(folder/"surface.json"), stats=table, items=metrics))
    print("HANDS", role, table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",required=True,type=int,choices=(0,*SEEDS))
    p.add_argument("--trial",default="http")
    c = p.parse_args()
    run(c.seed, c.trial)
