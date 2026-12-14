"""Reconstruct every returned chain, then compare FK, skinning, projection and routing."""
import numpy as np
import torch

from round1.codec import check, decode201, sha256
from round3.protocol import write, load_json
from round5.clean import digest
from round7.video import limbs
from round12.audit import motion
from round12.ledger import row_data, join
from round12.metrics import evaluate, held, chain_turn
from round12.surface import bootstrap, per_frame, summary
from round12.tracks import series, assemble, encode
from round13.attitude import measure
from round13.audit import verify_flow
from .replay import load, verified, ROLES
from .freeze import rigs

TOL = 2.e-5


def save_or_verify(path, obj):
    if not path.exists():
        write(path, obj)
    check(load_json(path) == obj, "audit changed")


def assess(group, path, doc, first, skeletons, skin, parts):
    ref, show = skeletons
    info, evidence = doc["identity"], doc["rows"]
    x, rest = assemble(path, evidence, group)
    data = torch.as_tensor(x, device="cuda", dtype=torch.float32)
    surface, delta = per_frame(skin[0], data, *skin[1:])
    buf, low, speed = encode(x, rest, parts)
    err = float(max(delta.max(), np.abs(surface[:, 1:3]-low).max()))
    check(err < TOL and surface[:20, 2].min() >= 0 and surface[:20, 2].max() < .007,
          "skin or start floor discrepancy")
    expected, prev = first, None
    angles = [decode201(first, ref)["pose_mats"][-1:]]
    items = []
    start = 20
    for r in group:
        key = r["case_id"]
        m = evidence[key]
        z = motion(path, key, m)
        normal, mats = verify_flow(z, expected, r, m, info["role"], ref, show, info, prev)
        a = evaluate(np.concatenate((z["past"], z["native"])), show, r)
        b = evaluate(np.concatenate((expected, normal)), ref, r, False)
        stop = start+r["n"]
        view = buf[start:stop, 344]
        mesh = summary(surface[start:stop], surface[start-1])
        meta = m["meta"]
        check(abs(mesh["body_m"]-meta["future_mesh_min_m"]) < TOL and
              abs(a["seam_max_m"]-meta["seam_max_m"]) < TOL and
              abs(a["seam_root_m"]-meta["seam_root_m"]) < TOL and
              abs(speed[start]-a["shoulder"]["join"]) < .001 and
              abs(speed[start+1:stop].max()-a["shoulder"]["peak"]) < .001, "response drift")
        vis = dict(lower_support=held((view == 2) | (view == 3), view == 1),
                   feet_m=float(low[start:stop, 1].min()), hands_m=float(low[start:stop, 0].min()))
        record = row_data(r, dict(native=a, study=b, **m["route"]), mesh, vis)
        tilt = measure(z["native"], show)
        record.update(first=abs(tilt[0, 0]), last=abs(tilt[-1, 0]), ms=m["ms_with_unpack"],
                      roll_peak=abs(tilt[:, 0]).max(), pitch_peak=abs(tilt[:, 1]).max(),
                      tail_peak=abs(tilt[24:, 0]).max(), fk_mm=m["fk_mm"],
                      peak_seam_dps=max(record["peak"], record["join"]),
                      late_med=abs(np.median(tilt[-12:, 0])), roll_med=abs(np.median(tilt[:, 0])))
        items.append(record)
        start, expected, prev = stop, normal[-20:], key
        angles.append(mats)
    check(len(x) == start, "length")
    chain = join(items, chain_turn(angles))
    chain["grounded"] = (all(t["contact"]["near"] >= 12 for t in items[:2])
                         if chain["label"] == "cycle" else None)
    return dict(**chain, items=items, frames=start, error_m=err), buf


@torch.inference_mode()
def main():
    p, plan, inputs = load()
    skeletons, parts = rigs(), limbs()
    skin = bootstrap()
    for role in ROLES:
        folder, doc = verified(role, plan)
        out = folder/"preview"
        out.mkdir(exist_ok=True)
        chains = {}
        for key, group in series(plan["rows"]).items():
            row, frames = assess(group, folder, doc, inputs[group[0]["prefix"]], skeletons, skin, parts)
            f = out/(key+".bin")
            if not f.exists():
                with f.open("xb") as handle:
                    handle.write(frames.tobytes())
            check(f.read_bytes() == frames.tobytes(), "preview drift")
            chains[key] = dict(row, sha=sha256(f))
        check(len(chains) == 32, "incomplete")
        save_or_verify(folder/"scores.json", dict(design=digest(plan), source=sha256(folder/"responses.json"),
                                                chains=chains))
        print("AUDITED", role, len(chains), "LBS_MAX_MM", max(t["error_m"] for t in chains.values())*1000)


if __name__ == "__main__":
    main()
