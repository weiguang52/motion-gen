"""Replay one frozen seed after the timed HTTP requests, without retraining.

Check the effect of real GPU smoothing and the upstream mesh floor on an
unchanged historical coordinate frame. The anchored variant is diagnostic only.
"""
import base64

import numpy as np

from round1.codec import check, decode201, sha256
from .clean import project
from .rig import rebase, WOOD, STUDY
from .origin import translation_offset


def to_motion(chunk, prefix, rest, display=None):
    raw = chunk["check_raw"]
    before = chunk["check_prefix"]
    xyz = chunk["motion"].transpose(2, 0, 1)
    n = len(raw)
    check(np.isfinite(raw).all() and np.isfinite(before).all() and np.isfinite(xyz).all(),
          "nonfinite export")
    y = np.column_stack([chunk["transl"], chunk["native_rot6d"][:, :22].reshape(n, 132),
                         (xyz-xyz[:, :1]).reshape(n, 66)]).astype(np.float32)
    check(prefix.shape == (20, 201) and raw.shape == y.shape == (n, 201)
          and before.shape == (20, 3) and xyz.shape == (n, 22, 3), "check dimensions")
    display = rest if display is None else display
    delta = float(np.max(np.abs(decode201(y, display)["joints"]-xyz)))
    check(delta < 1.e-4, "GPU to CPU FK mismatch")
    native = y
    y, joints = rebase(native, display, rest)
    check(np.max(np.abs(joints[:, 0]-xyz[:, 0])) < 1.e-5, "pelvis changed")
    # Only the returned history and the known history are used to estimate
    # the constant vertical offset. Exclude the five boundary frames per side.
    shift = translation_offset(before, prefix, rest, display)
    anchored = y.copy()
    anchored[:, 1] -= shift
    return {"raw": raw, "native": native, "export": y, "relative": anchored}, shift, delta


def counts(rows, stats, per_kind=40):
    groups = {}
    for kind in ("express", "hold", "rise"):
        entries = [stats[r["case_id"]] for r in rows if r["condition"] == kind]
        check(len(entries) == per_kind, "case count")
        groups[kind] = {k: sum(v[k] for v in entries) for k in
                        ("continuous_success", "seam_ok", "warning", "floor")}
    groups["seam"] = sum(x["seam_ok"] for x in stats.values())
    groups["peak_deg_s"] = np.percentile([x["angular_peak"] for x in stats.values()],
                                         [50, 95, 100]).tolist()
    groups["over_740"] = sum(x["angular_peak"] > 740. for x in stats.values())
    groups["joint"] = sum(x["continuous_success"] for x in stats.values())
    groups["seam_root_cm"] = np.percentile([x["seam_root_m"]*100 for x in stats.values()],
                                           [50, 95, 100]).tolist()
    return groups


def audit(worker, role, out):
    from round3.protocol import load_json, write
    from round4.baselines import datasets, PROTOCOL
    from round4.evidence import score
    sets, past = datasets()
    rows = [r for r in sets["primary"] if r["prefix_id"] and r["seed"] == 11]
    check(len({r["case_id"] for r in rows}) == len(rows) == 120, "wrong postprocess probe")
    folder = project()/"evaluation/all"
    meta = load_json(folder/"summary.json")
    check(sha256(folder/"scores.json") == meta["scores_sha256"] and meta["protocol"] == PROTOCOL,
          "original evaluation changed")
    full = load_json(folder/"scores.json")[role]["primary"]
    tests = {k: {} for k in ("offline", "raw", "native", "export", "relative")}
    check_dir = out/"post"
    check_dir.mkdir(exist_ok=False)
    hashes = {}
    shifts, diffs = [], []
    for i, row in enumerate(rows):
        cid, n = row["case_id"], row["future_frames"]
        hist = past[row["prefix_id"]]
        prefix, rig = hist["hy"], hist["rest_joints"]
        req = dict(text=row["prompt"], seed=row["seed"], sampling_steps=16, guidance_scale=5.,
                   num_frames=n, history=base64.b64encode(prefix.astype("<f4").tobytes()).decode("ascii"))
        chunk = worker.rpc("generate", request=req, audit=True)
        check(chunk["meta"]["model_forward_calls"] == 16 and chunk["variant"] == role
              and chunk["frames"] == n, "wrong replay")
        meta = chunk["source_metadata"]
        check(meta["display_rig_sha256"] == WOOD and meta["history_rig_sha256"] == STUDY, "changed rig")
        display = np.asarray(meta["rest_joints"], np.float32)
        outputs, shift, diff = to_motion(chunk, prefix, rig, display)
        shown = rebase(prefix, rig, display)[0]
        tests["offline"][cid] = full[cid]
        for k, x in outputs.items():
            first, skeleton = (shown, display) if k == "native" else (prefix, rig)
            tests[k][cid] = score(np.concatenate([first, x]), row, skeleton)
        file = check_dir/(cid+".npz")
        with file.open("xb") as fp:
            np.savez(fp, **outputs, shift=shift, fk_error_m=diff)
        hashes[cid] = sha256(file)
        shifts.append(shift)
        diffs.append(diff)
        if (i+1) % 40 == 0:
            print("EXPORT", role, i+1, "of 120", flush=True)
    groups = {k: counts(rows, vals) for k, vals in tests.items()}
    write(out/"export-check.json", dict(variant=role, protocol=PROTOCOL, pilot_seed=11,
          stats=groups, hashes=hashes, fk_max_mm=max(diffs)*1000, results=tests,
          abs_vertical_cm=np.percentile(np.abs(shifts)*100, [50, 95, 100]).tolist()))
    print("EXPORT_CHECK", role, [(k, v["seam"], v["joint"]) for k, v in groups.items()], flush=True)
