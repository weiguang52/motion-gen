"""Recheck all 600 original continuation tasks using the actual serialized NPY.

No training, no cherry-picking. This is separate from the locked offline score.
"""
import numpy as np

from round1.codec import PARENTS, check, decode201, sha256
from round3.protocol import load_json, write
from round4.baselines import datasets, PROTOCOL
from round4.evidence import score
from .clean import project
from .postcheck import counts
from .rig import rebase, STUDY, WOOD


def from_npy(d, rest):
    n = int(d["lengths"][0])
    s = d["source_metadata"]
    check(s["history_rig_sha256"] == STUDY and s["display_rig_sha256"] == WOOD
          and np.array_equal(s["parents"], PARENTS) and s["history_frames"] == 20,
          "wrong output rig")
    display = np.asarray(s["rest_joints"], np.float32)
    xyz = d["motion"][0].transpose(2, 0, 1)
    check(np.array_equal(d["robot"]["root_pos"][0], xyz[:, 0]) and
          np.array_equal(d["robot"]["joints_xyz"], d["motion"]), "robot fields out of date")
    x = np.column_stack([d["transl"][0], d["native_rot6d"][0].reshape(n, 132),
                         (xyz-xyz[:, :1]).reshape(n, 66)]).astype(np.float32)
    c = decode201(x, display)
    err = float(np.abs(c["joints"]-xyz).max())
    rot = c["pose_mats"]
    check(err < 1.e-4 and np.max(np.abs(rot[:, 0]-d["global_orient"][0])) < 1.e-4
          and np.max(np.abs(rot[:, 1:]-d["local_rot_mats"][0, :, 1:])) < 1.e-4,
          "inconsistent serialized geometry")
    research, j = rebase(x, display, rest)
    check(np.max(np.abs(j[:, 0]-xyz[:, 0])) < 1.e-5, "pelvis drift")
    return x, display, research, err


def mesh_stats(entries):
    x = list(entries)
    total = sum(r["frames"] for r in x)
    keys = ("future_mesh_min_m", "past_mesh_min_m", "mesh_median_m", "shift_m")
    out = {k: np.percentile([v[k]*100 for v in x], [0, 5, 50, 95, 100]).tolist() for k in keys}
    out["frames"] = total
    out["n"] = len(x)
    for cm in (1, 5, 10):
        key = "mesh_low_"+str(cm)
        out[key] = sum(r[key] for r in x)
        out["clips_"+key] = sum(r[key] > 0 for r in x)
        out["frequent_"+key] = sum(r[key] > .1*r["frames"] for r in x)
    return out


def verify_response(session, url, request, role, past, output):
    sets, _ = datasets()
    cases = [r for r in sets["primary"] if r["prefix_id"]]
    folder = project()/"http"/role
    stock = load_json(folder/"export-check.json")
    check(len(cases) == 600 and stock["protocol"] == PROTOCOL and stock["variant"] == role,
          "expected 600 continuations with stock subset")
    by_rig = dict(native={}, normalized={})
    mesh, checks, deltas = {}, {}, []
    dest = output/"motions"
    dest.mkdir(exist_ok=False)
    for i, r in enumerate(cases):
        key = r["case_id"]
        task = dict(text=r["prompt"], num_frames=r["future_frames"], seed=r["seed"], prefix=r["prefix_id"])
        data = request(session, url, task, past, role, hit=None, capture=True)
        m = data["segment_meta"][0]
        check(m["history_origin"] and m["seed"] == r["seed"] and data["text"] == [[r["prompt"]]],
              "not an anchored replay")
        h = past[r["prefix_id"]]
        rest = h["rest_joints"]
        x, display, normalized, err = from_npy(data, rest)
        shown, _ = rebase(h["hy"], rest, display)
        by_rig["native"][key] = score(np.concatenate([shown, x]), r, display)
        by_rig["normalized"][key] = score(np.concatenate([h["hy"], normalized]), r, rest)
        mesh[key] = dict(frames=len(x), task=r["condition"], fk_mm=err*1000,
                         **{k: m[k] for k in ("shift_m", "future_mesh_min_m", "past_mesh_min_m",
                              "mesh_low_1", "mesh_low_5", "mesh_low_10", "mesh_median_m")})
        if key in stock["hashes"]:
            f = folder/"post"/(key+".npz")
            check(sha256(f) == stock["hashes"][key], "stock diagnostics changed")
            with np.load(f, allow_pickle=False) as a:
                d = decode201(a["relative"], rest)["joints"]-decode201(normalized, rest)["joints"]
            deltas.append(float(np.linalg.norm(d, axis=-1).max()*1000))
        fn = dest/(key+".npz")
        with fn.open("xb") as f:
            np.savez(f, native=x, rest=display)
        checks[key] = sha256(fn)
        if (i+1) % 60 == 0:
            print("NPY", role, i+1, "of", len(cases), flush=True)
    check(len(deltas) == 120 and len(checks) == 600 and np.isfinite(deltas).all(), "missing comparisons")
    summary = {k: counts(cases, v, per_kind=200) for k, v in by_rig.items()}
    groups = {k: mesh_stats(x for x in mesh.values() if k == "all" or x["task"] == k)
              for k in ("all", "express", "hold", "rise")}
    out = dict(protocol=PROTOCOL, variant=role, sha256=checks, scores=by_rig, mesh=mesh, stats=summary,
               mesh_stats=groups, fk_max_mm=max(r["fk_mm"] for r in mesh.values()),
               replay_delta_max_mm=max(deltas), stock_subset=len(deltas))
    write(output/"serialized.json", out)
    print("VERIFIED_NPY", role, len(checks), summary["normalized"]["seam"], max(deltas), flush=True)
