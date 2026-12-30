"""Rebuild the full display mesh from exported rotations for both campaigns."""
import argparse

import numpy as np
import torch

from round1.codec import check, read_npz, sha256
from round6.plane import rot
from round12.plan import load
from round12.surface import bootstrap, per_frame, summary
from .audit import verified, motion
from .body import Body
from .paths import root, code, record, ROLES


@torch.inference_mode()
def run(role, phase, verify):
    out, evidence = verified(role, phase)
    if phase == "restart":
        from .capture import prior_rows
        rows = prior_rows()
    else:
        rows = load()["rows"]
    model, mask, *parts = bootstrap()
    body = Body().to("cuda").eval()
    print("MESH_REGIONS", [len(x) for x in mask])
    source = {}
    for r in rows:
        if r["turn"] == 1:
            source.setdefault(r["prefix"], r["case_id"])

    def batch(values):
        data = torch.as_tensor(np.concatenate(values), device=model.j_template.device, dtype=torch.float32)
        measured, gap = per_frame(model, data, mask, *parts)
        approx = []
        for chunk in data.split(256):
            c = body.low(body.world(rot(chunk[None])))[0]+chunk[:, 1:2]+body.rest[0, 1]
            approx.append(torch.stack((c.amin(-1), c[:, 4:].amin(-1), c[:, :2].amin(-1), c[:, 2]), -1))
        gap = np.r_[gap, np.abs(measured-torch.cat(approx).cpu().numpy()).max(axis=0)]
        return measured, gap

    past, gap = batch([motion(out, cid, evidence["rows"][cid])["past"] for cid in source.values()])
    histories = dict(zip(source, np.split(past, len(source))))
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
    target = root()/(("mesh_" if phase=="http" else "floor_mesh_")+role+".npz")
    if not verify:
        with target.open("xb") as f:
            np.savez(f, **curves, **histories)
    saved = read_npz(target)
    check(set(saved) == set(curves) | set(histories) and
          all(np.array_equal(saved[k], v) for k, v in {**curves, **histories}.items()), "mesh drift")
    doc = dict(role=role, cases=scores, source=sha256(out/"responses.json"), sha=sha256(target),
               methods=code("surface", "body"), vertices=[24256]+[len(x) for x in mask],
               worst_m=maximum, gaps_m=gap.tolist())
    record(target.with_suffix(".json"), doc, verify)
    for name in ("feet", "hands", "body"):
        print(name, sum(v[name+"5"]>0 for v in scores.values()), min(v[name+"_m"] for v in scores.values()))
    print("MESH_OK", role, len(curves), maximum, gap, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ROLES)
    p.add_argument("phase", choices=("http", "restart"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    run(a.role, a.phase, a.verify)
