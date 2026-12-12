"""Executable four-file contract. A missing robot track is explicitly unavailable."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from .codec import (RIG_SHA256, check, check_canonical, read_npz,
                    rotation_matrix, sha256)

SCHEMA = "motion_reference_v1"
FILES = ("human_motion.npz", "contacts.npz", "robot_ref.npz")
SITES = ("left_ankle", "left_foot", "right_ankle", "right_foot",
         "left_wrist", "right_wrist", "pelvis", "left_knee", "right_knee")
SUPPORTS = ("standing", "floor_seated", "kneeling", "descending", "rising", "other")
AXES = "right-handed Y-up; metres, radians, seconds; column vectors"
ROBOT_AXES = "right-handed Z-up; metres, radians, seconds; active wxyz"


def array(z, key, shape, kinds="f"):
    x = np.asarray(z[key])
    check(x.shape == shape and x.dtype.kind in kinds, f"bad {key} layout")
    if x.dtype.kind not in "US":
        check(np.isfinite(x).all(), "nonfinite "+key)
    return x


def checked_keys(d, fields):
    check(set(d) == set(fields.split()), "unknown/missing fields "+str(set(d)^set(fields.split())))


def human(c):
    check_canonical(c)
    n = len(c["joints"])
    return dict(time_s=c["timestamps"], fps=c["fps"], pelvis_world_m=c["joints"][:, 0],
                root_R_world=c["pose_mats"][:, 0], body_R_parent=c["pose_mats"][:, 1:],
                joints_fk_m=c["joints"], smpl_trans_m=c["transl"], rest_joints_m=c["rest_joints"],
                rotation_valid=np.ones((n, 22), bool), joint_names=c["joint_names"], parents=c["parents"])


def check_human(h):
    checked_keys(h, "time_s fps pelvis_world_m root_R_world body_R_parent joints_fk_m "
                    "smpl_trans_m rest_joints_m rotation_valid joint_names parents")
    n = len(h["time_s"])
    check(n >= 2, "short sequence")
    r = np.concatenate((array(h, "root_R_world", (n, 3, 3))[:, None],
                        array(h, "body_R_parent", (n, 21, 3, 3))), axis=1)
    array(h, "rotation_valid", (n, 22), "b")
    array(h, "parents", (22,), "i")
    array(h, "joint_names", (22,), "U")
    pelvis = array(h, "pelvis_world_m", (n, 3))
    check(np.allclose(pelvis, h["joints_fk_m"][:, 0], atol=1e-5, rtol=0), "pelvis != FK root")
    check_canonical(dict(fps=h["fps"], timestamps=h["time_s"], joints=h["joints_fk_m"],
                         pose_mats=r, transl=h["smpl_trans_m"], rest_joints=h["rest_joints_m"],
                         parents=h["parents"], joint_names=h["joint_names"], betas=np.zeros(10)))
    return n


def contacts(h, events=()):
    """Geometric hints only. A negative sentinel is never a supervised negative."""
    n = len(h["time_s"])
    shape = (n, len(SITES))
    feet = h["joints_fk_m"][:, [7, 10, 8, 11]]
    speed = np.linalg.norm(np.gradient(feet, h["time_s"], axis=0), axis=-1)
    candidate = np.full(shape, -1, np.int8)
    candidate[:, :4] = (np.abs(feet[..., 1]) <= .08) & (speed <= .20)
    return dict(time_s=h["time_s"], sites=np.array(SITES), candidate=candidate,
                reviewed_label=np.full(shape, -1, np.int8), valid=np.zeros(shape, bool),
                confidence=np.full(shape, -1., np.float32), support_state=np.full(n, -1, np.int8),
                events_json=np.array(json.dumps(list(events), ensure_ascii=False, allow_nan=False)))


def labels(z, shape, label, mask):
    state = array(z, label, shape, "i")
    valid = array(z, mask, shape, "b")
    check(np.isin(state, (-1, 0, 1)).all() and np.array_equal(valid, state >= 0), "label vs valid")
    return valid


def check_contacts(h, z):
    checked_keys(z, "time_s sites candidate reviewed_label valid confidence support_state events_json")
    n = len(h["time_s"])
    check(np.array_equal(array(z, "time_s", (n,)), h["time_s"]), "misaligned contact clock")
    check(np.array_equal(array(z, "sites", (len(SITES),), "U"), SITES), "site order")
    shape = (n, len(SITES))
    check(np.isin(array(z, "candidate", shape, "i"), (-1, 0, 1)).all(), "candidate")
    valid = labels(z, shape, "reviewed_label", "valid")
    conf = array(z, "confidence", shape)
    check((conf[~valid] == -1).all() and ((conf[valid] >= 0) & (conf[valid] <= 1)).all(), "confidence")
    check(np.isin(array(z, "support_state", (n,), "i"), range(-1, len(SUPPORTS))).all(), "support")
    events = json.loads(str(array(z, "events_json", (), "U")))
    json.dumps(events, allow_nan=False)
    check(isinstance(events, list), "events must be a list")
    for e in events:
        check(isinstance(e, dict) and 0 <= e["start_s"] < e["end_s"] <= n/30+1e-8, "event range")
        check(e["side"] in ("left", "right", "both", "none", "unknown"), "event side")
        check(all(isinstance(e[k], str) and e[k].strip() for k in
                  ("text", "part", "source", "start_support", "end_support")), "event provenance")
        check(type(e["order"]) is int and e["order"] >= 0, "event order")


def unavailable():
    return dict(available=np.array(False), reason=np.array("pending_urdf_retarget_and_validation"))


def check_robot(r, duration):
    if not bool(array(r, "available", (), "b")):
        checked_keys(r, "available reason")
        check(str(array(r, "reason", (), "U")).strip(), "empty reason")
        return False
    checked_keys(r, "available urdf_sha256 time_s fps joint_names body_names foot_sites base_pos_w "
                    "base_quat_wxyz q dq body_pos_w body_quat_wxyz body_vel_w body_omega_w "
                    "foot_points_w foot_contact foot_valid tracking_weight tracking_valid")
    check(re.fullmatch("[a-f0-9]{64}", str(array(r, "urdf_sha256", (), "U"))), "URDF fingerprint")
    n = len(r["time_s"])
    d, l, k = (len(r[name]) for name in ("joint_names", "body_names", "foot_sites"))
    check(n >= 2 and d > 0 and l > 0 and k >= 4, "missing robot channels")
    for key, count in zip(("joint_names", "body_names", "foot_sites"), (d, l, k)):
        names = array(r, key, (count,), "U")
        check(len(set(names)) == count and all(x.strip() for x in names), "ambiguous robot names")
    clock = array(r, "time_s", (n,))
    rate = float(array(r, "fps", ()))
    check(rate > 0 and np.allclose(clock, np.arange(n)/rate, rtol=0, atol=1e-5)
          and abs(clock[-1]-duration) < 1/rate+1e-7, "robot clock")
    for name, shape in (("q", (n, d)), ("dq", (n, d)), ("body_pos_w", (n, l, 3)),
                        ("body_vel_w", (n, l, 3)), ("body_omega_w", (n, l, 3)),
                        ("foot_points_w", (n, k, 3)), ("base_pos_w", (n, 3))):
        array(r, name, shape)
    for name, shape in (("body_quat_wxyz", (n, l, 4)), ("base_quat_wxyz", (n, 4))):
        quat = array(r, name, shape)
        check(np.allclose(np.linalg.norm(quat, axis=-1), 1, atol=1e-4), "robot quaternion")
        check(((quat[1:]*quat[:-1]).sum(-1) >= -1e-6).all(), "quaternion sign discontinuity")
    labels(r, (n, k), "foot_contact", "foot_valid")
    weights = array(r, "tracking_weight", (n, l))
    valid = array(r, "tracking_valid", (n, l), "b")
    check((weights >= 0).all() and (weights[~valid] == 0).all(), "tracking weights")
    return True


def check_lineage(m):
    p = m["source_provenance"]
    # Reject NaN inside nested JSON fields as well as in the arrays.
    json.dumps(m, allow_nan=False)
    if m["split"] == "generated":
        for name in ("model_sha256", "statistics_sha256"):
            check(re.fullmatch("[a-f0-9]{64}", p[name]), "model lineage")
        check(p["prompt"].strip() and type(p["seed"]) is int and
              isinstance(p["sampler"], dict) and p["sampler"], "sampling metadata")
        return
    check(p["sample_id"].strip() and p["source_fps"] > 0 and isinstance(p["source"], dict)
          and p["source"] and set(p["hashes"]) == {"source_pose", "canonical30"}, "source identity")
    for name in ("source_pose", "canonical30"):
        check(re.fullmatch("[a-f0-9]{64}", p["hashes"][name]), "source hashes")
    transform, inverse = (np.asarray(p[k], float) for k in ("canonical_from_source", "source_from_canonical"))
    check(transform.shape == inverse.shape == (4, 4) and rotation_matrix(transform[:3, :3])
          and np.allclose(transform[3], [0, 0, 0, 1])
          and np.allclose(transform @ inverse, np.eye(4), atol=1e-7), "source alignment")
    for k in ("frame_index", "source_times"):
        v = np.asarray(p[k], float)
        check(v.shape == (m["frames"],) and np.isfinite(v).all() and (np.diff(v) > 0).all(), k)
    check(np.allclose(np.diff(p["source_times"]), 1./30, atol=1e-7), "source timestamps")


def validate(folder, require_robot=False):
    folder = Path(folder)
    check({f.name for f in folder.iterdir()} == {*FILES, "manifest.json"}
          and all(f.is_file() and not f.is_symlink() for f in folder.iterdir()), "unexpected files")
    m = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    checked_keys(m, "schema fps frames coordinates robot_coordinates rig_sha256 reviewer "
                    "robot_available license_scope split source_provenance support_codes contact_method sha256")
    check(type(m["frames"]) is int and isinstance(m["reviewer"], str)
          and isinstance(m["contact_method"], str) and m["contact_method"].strip(), "manifest fields")
    check(m["schema"] == SCHEMA and m["fps"] == 30 and m["coordinates"] == AXES
          and m["robot_coordinates"] == ROBOT_AXES and m["rig_sha256"] == RIG_SHA256
          and m["support_codes"] == list(SUPPORTS) and m["license_scope"].strip()
          and m["split"] in ("train", "val", "test", "diagnostic", "generated")
          and isinstance(m["source_provenance"], dict) and bool(m["source_provenance"]), "metadata")
    check_lineage(m)
    check(m["sha256"] == {k: sha256(folder/k) for k in FILES}, "array checksum mismatch")
    h, z, r = (read_npz(folder/k) for k in FILES)
    check(m["frames"] == check_human(h), "frame mismatch")
    check_contacts(h, z)
    if z["valid"].any() or (z["support_state"] >= 0).any():
        check(m.get("reviewer", "").strip(), "review attribution")
    ready = check_robot(r, float(h["time_s"][-1]))
    check(m["robot_available"] is ready and (ready or not require_robot), "robot unavailable")
    return m


def write(folder, h, z, r, *, source_provenance, license_scope, split, reviewer=""):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    for key, data in zip(FILES, (h, z, r)):
        check(all(not np.asarray(v).dtype.hasobject for v in data.values()), "object arrays forbidden")
        with (folder/key).open("xb") as f:
            np.savez_compressed(f, **data)
    manifest = dict(schema=SCHEMA, fps=30, frames=len(h["time_s"]), coordinates=AXES,
                    robot_coordinates=ROBOT_AXES, rig_sha256=RIG_SHA256, reviewer=reviewer,
                    robot_available=bool(r["available"]), license_scope=license_scope, split=split,
                    source_provenance=source_provenance, support_codes=SUPPORTS,
                    contact_method="human proxy |height|<=0.08 m and speed<=0.20 m/s; no force sensing",
                    sha256={k: sha256(folder/k) for k in FILES})
    with (folder/"manifest.json").open("x", encoding="utf8") as f:
        json.dump(manifest, f, ensure_ascii=False, allow_nan=False, indent=2)
    return validate(folder)


def from_native(root, sid, output):
    check(re.fullmatch("[A-Za-z0-9_-]+", sid), "sample id")
    m = json.loads((root/"metadata"/(sid+".json")).read_text(encoding="utf8"))
    path = root/"canonical30"/(sid+".npz")
    check(m["sample_id"] == sid and sha256(path) == m["sha256"]["canonical30"]
          and m["target_model_sha256"] == RIG_SHA256 and m["schema_version"] == "native_motion_v1"
          and m["export_revision"] == "canonical30_v1", "bad native provenance")
    c = read_npz(path)
    h = human(c)
    p = dict(source=m["source_provenance"], hashes=m["sha256"], source_fps=m["source_fps"],
             frame_index=c["source_frame_index"].tolist(), source_times=c["source_times"].tolist(),
             canonical_from_source=c["canonical_from_source"].tolist(),
             source_from_canonical=c["source_from_canonical"].tolist(), sample_id=sid)
    return write(output, h, contacts(h), unavailable(), source_provenance=p,
                 license_scope=m["license_scope"], split="diagnostic")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--native", type=Path)
    cli.add_argument("--id")
    cli.add_argument("--require-robot", action="store_true")
    a = cli.parse_args()
    if a.native:
        check(a.id is not None, "provide a native sample id")
        from_native(a.native, a.id, a.directory)
    meta = validate(a.directory, a.require_robot)
    print(meta["schema"], meta["frames"], "robot_available", meta["robot_available"])
