"""Full display-template skinning on the exact returned clips. No vertical realignment."""
import argparse
from pathlib import Path

import numpy as np
import torch

from round1.codec import check, PARENTS, read_npz, sha256
from round3.protocol import load_json
from round6.plane import Plane, geometry, rot
from round7.sole import Sole, template
from round8.fingers import Fingers, geometry as hands
from round11.paths import device
from .audit import verified, motion
from .histories import read, rigs
from .metrics import DEEP
from .paths import root, code, record, ROLES
from .plan import load


def masks(model):
    owner = model.skin_indices.gather(1, model.skin_weights.argmax(1, keepdim=True)).flatten()
    hand = owner >= 20
    foot = (owner == 7) | (owner == 8) | (owner == 10) | (owner == 11)
    # Proximal pelvis/hip region is an extra clearance diagnostic only.
    prox = torch.linalg.norm(model.v_template-model.j_template[:1], dim=-1)
    seat = (owner <= 2) & (prox <= .20)
    ids = [torch.where(m)[0] for m in (hand, foot, seat)]
    check([len(x) for x in ids[:2]] == [4598, 2892] and len(ids[2]) >= 40,
          "different wooden template")
    return ids


def per_frame(model, x, selected, sole, plane, fingers):
    """Minimum y for body / hands / feet / pelvis. Check against the previous analytic paths."""
    lows, error = [], []
    for u in x.split(64):
        data = model(dict(rot6d=u[:, 3:135].reshape(-1, 22, 6), trans=u[:, :3]))
        y = data["vertices"][:, :, 1]
        check(y.shape == (len(u), 24256), "unexpected vertex count")
        low = torch.stack([y.amin(1)] + [y[:, group].amin(1) for group in selected], -1)
        r = rot(u[None])
        height = u[None, :, 1]+model.j_template[0, 1]
        s = sole.measure(r, height-sole.rest[0, 1])[0].amin(-1)
        h = fingers.measure(r, height-plane.rest[0, 1], plane)[0][0].amin(-1)
        error.append(torch.stack(((s-low[:, 2]).abs().max(), (h-low[:, 1]).abs().max())))
        lows.append(low)
    return torch.cat(lows).cpu().numpy(), torch.stack(error).amax(0).cpu().numpy()


def summary(values, previous):
    check(values.ndim == 2 and values.shape[1] == 4 and np.isfinite(values).all(), "bad surface")
    out = dict(frames=len(values), seat_end_m=float(np.median(values[-15:, 3])),
               near=int((np.abs(values[-15:, 3]) <= .03).sum()),
               floating=int((values[:, 2] > .08).sum()))
    for i, k in enumerate(("body", "hands", "feet", "seat")):
        y = values[:, i]
        out[k+"_m"] = float(y.min())
        out[k+"_at"] = int(np.argmin(y))
        out[k+"5"] = int((y < DEEP).sum())
        out[k+"1"] = int((y < -.01).sum())
        out[k+"_past"] = bool(previous[i] < DEEP)
        out[k+"_late"] = int((y[6:] < DEEP).sum())
    return out


def bootstrap():
    from hymotion.pipeline.body_model import WoodenMesh
    device()
    model = WoodenMesh().eval().cuda()
    check(np.array_equal(model.parents.cpu().numpy()[:22], PARENTS) and
          np.array_equal(model.j_template[:22].cpu().numpy(), rigs()[1]), "rig mismatch")
    return (model, masks(model), Sole(template()).eval().cuda(), Plane(*geometry()).eval().cuda(),
            Fingers(hands()).eval().cuda())


@torch.inference_mode()
def run(role, verify):
    out, evidence = verified(role)
    rows = load()["rows"]
    model, mask, *parts = bootstrap()
    print("MESH_REGIONS", [len(x) for x in mask])
    # Audit the 16 *actual* issuing histories. Never discard a sample for an inherited contact.
    source = [r for r in rows if r["phase"] == "single" and r["case_id"].endswith("_00_0-1")]
    check(len({r["prefix"] for r in source}) == len(source) == 16, "source bank")
    def batch(values):
        data = torch.as_tensor(np.concatenate(values), device=model.j_template.device, dtype=torch.float32)
        return per_frame(model, data, mask, *parts)
    past, gap = batch([motion(out, r["case_id"], evidence["rows"][r["case_id"]])["past"] for r in source])
    histories = dict(zip((r["prefix"] for r in source), np.split(past, len(source))))
    curves, scores, maximum = {}, {}, 0.
    for i in range(0, len(rows), 12):
        subset = rows[i:i+12]
        clips = [motion(out, r["case_id"], evidence["rows"][r["case_id"]])["native"] for r in subset]
        data, error = batch(clips)
        gap = np.maximum(gap, error)
        for r, v in zip(subset, np.split(data, np.cumsum([len(x) for x in clips])[:-1])):
            cid = r["case_id"]
            m = evidence["rows"][cid]
            p = histories[r["prefix"]] if m["prev"] is None else curves[m["prev"]][-20:]
            check(len(v) == r["n"] and len(p) == 20, "surface frames")
            maximum = max(maximum, abs(float(v[:, 0].min())-m["meta"]["future_mesh_min_m"]))
            scores[cid] = summary(v, p[-1])
            curves[cid] = v
        if i % 384 == 0:
            print("MESH", role, i, len(rows), maximum, flush=True)
    check(maximum < 2.e-5 and float(gap.max()) < 2.e-5, "LBS/worker disagreement")
    target = root()/("mesh_"+role+".npz")
    if not verify:
        with target.open("xb") as f:
            np.savez(f, **curves, **histories)
    saved = read_npz(target)
    check(set(saved) == set(curves) | set(histories) and
          all(np.array_equal(saved[k], v) for k, v in {**curves, **histories}.items()), "mesh drift")
    doc = dict(role=role, cases=scores, source=sha256(out/"responses.json"), sha=sha256(target),
               methods=code("surface", "metrics"), vertices=[24256]+[len(x) for x in mask],
               worst_m=maximum, gaps_m=gap.tolist())
    record(target.with_suffix(".json"), doc, verify)
    print("MESH_OK", role, len(curves), maximum, gap, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ROLES)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.role, a.verify)
