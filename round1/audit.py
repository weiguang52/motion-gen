"""Offline numeric audit. A fixed-rig round trip and raw HY network residual are different tests."""
import argparse
import json
from pathlib import Path

import numpy as np

from .codec import (PARENTS, RIG_SHA256, check, decode201, decode272, encode201, encode272,
                    forward_kinematics, max_mm, read_npz, rot6d_to_matrix, sha256, yaw_matrix)


def empirical(latent, rests):
    check(latent.ndim == 3 and latent.shape[-1] == 201 and np.isfinite(latent).all(), "latent")
    x = latent.reshape(-1, 201)
    r = rot6d_to_matrix(x[:, 3:135].reshape(-1, 22, 6))
    tail = x[:, 135:].reshape(-1, 22, 3)
    yaw = yaw_matrix(np.arctan2(r[:, 0, 0, 2], r[:, 0, 2, 2]))
    def stats(d):
        mm = np.linalg.norm(d-tail, axis=-1)*1000
        return dict(mean=float(mm.mean()), p50=float(np.median(mm)),
                    p95=float(np.percentile(mm, 95)), max=float(mm.max()))
    results = {}
    for name, rest in rests.items():
        p, _ = forward_kinematics(r, rest, PARENTS, x[:, :3])
        rel = p-p[:, :1]
        results[name] = dict(pelvis=stats(rel), absolute=stats(p), no_translation=stats(p-x[:, None, :3]),
                             remove_yaw=stats(rel@yaw), root_local=stats(rel@r[:, 0]),
                             parent_offsets=stats(p-p[:, PARENTS]))
    return dict(shape=list(latent.shape), residual_mm=results)


def audit(roots, reference=False):
    if reference:
        from data_loaders.humanml.scripts.motion_272 import encode_native_numpy, recover_numpy
    results, rest = [], None
    for root in roots:
        for f in sorted((root/"metadata").glob("*.json")):
            meta = json.loads(f.read_text(encoding="utf8"))
            check(meta["target_model_sha256"] == RIG_SHA256 and meta["sample_id"] == f.stem
                  and meta["schema_version"] == "native_motion_v1"
                  and meta["export_revision"] == "canonical30_v1", "unexpected source or rig")
            data = root/"canonical30"/(f.stem+".npz")
            check(sha256(data) == meta["sha256"]["canonical30"], "digest mismatch")
            c = read_npz(data)
            if rest is None:
                rest = c["rest_joints"]
            check(np.array_equal(rest, c["rest_joints"]), "mixed skeletons")
            xyz = c["joints"]
            m = dict(sample_id=f.stem, frames=len(xyz))
            a = encode201(c)
            x, state = encode272(c)
            for name, rebuilt in (("hy", decode201(a, rest)), ("v2", decode272(x, rest, state))):
                m[name+"_mm"] = max_mm(xyz, rebuilt["joints"])
                m[name+"_rot"] = float(abs(c["pose_mats"]-rebuilt["pose_mats"]).max())
                check(m[name+"_mm"] < .1 and m[name+"_rot"] < 2e-5, "round trip "+f.stem)
            if reference:
                y, h = encode_native_numpy(xyz, c["pose_mats"])
                m["ref_encoder"] = float(abs(x-y).max())
                check(m["ref_encoder"] < 1e-6 and np.allclose(h, state["heading"]), "272 reference")
                observed, r = recover_numpy(x)
                dec = decode272(x, rest)
                m["ref_decoder_mm"] = max_mm(dec["joints"], observed)
                check(m["ref_decoder_mm"] < .1 and np.max(abs(dec["pose_mats"]-r)) < 2e-5,
                      "272 decoder reference")
            results.append(m)
    check(results and len({r["sample_id"] for r in results}) == len(results), "empty or duplicate")
    high = {k: max(r[k] for r in results) for k in results[0] if k not in ("sample_id", "frames")}
    return dict(count=len(results), frames=sum(r["frames"] for r in results), maxima=high,
                records=results), rest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="+")
    p.add_argument("--reference", action="store_true", help="Import original motion_272 encoder/decoder")
    p.add_argument("--probe", type=Path, help="Numeric NPZ containing unsmoothed latent and HY rig")
    p.add_argument("--extra-rigs", type=Path, help="Optional trusted NPZ of named [22,3] neutral rigs")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result, rest = audit(a.root, a.reference)
    if a.probe:
        z = read_npz(a.probe)
        rests = dict(zero=rest, wooden=z["rest"])
        if a.extra_rigs:
            extra = read_npz(a.extra_rigs)
            check(not rests.keys() & extra.keys(), "duplicate rig")
            rests.update(extra)
        result["empirical"] = empirical(z["latent"], rests)
        result["probe_sha256"] = sha256(a.probe)
    with a.output.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print({k: result[k] for k in ("count", "frames", "maxima")})


if __name__ == "__main__":
    main()
