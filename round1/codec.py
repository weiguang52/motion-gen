"""Native 30 Hz SMPL body rotations. No IK, alignment by reflection or mesh assets."""
import hashlib
from pathlib import Path

import numpy as np

from importlib.util import module_from_spec, spec_from_file_location

# The frozen 272 project also has a top-level 'serve'. Load exactly this repo's
# pure NumPy helper without replacing packages in the upstream process.
_spec = spec_from_file_location("_round1_fk", Path(__file__).resolve().parents[1] /
                                "serve" / "hymotion_export.py")
_fk = module_from_spec(_spec)
_spec.loader.exec_module(_fk)
PARENTS = _fk.PARENTS
forward_kinematics = _fk.forward_kinematics
rot6d_to_matrix = _fk.rot6d_to_matrix


JOINTS = ("pelvis left_hip right_hip spine1 left_knee right_knee spine2 left_ankle "
          "right_ankle spine3 left_foot right_foot neck left_collar right_collar head "
          "left_shoulder right_shoulder left_elbow right_elbow left_wrist right_wrist").split()
RIG_SHA256 = "98e65c74ad9b998783132f00880d1025a8d64b158e040e6ef13a557e5098bc42"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {name: z[name] for name in z.files}


def max_mm(x, y):
    return float(np.linalg.norm(np.asarray(x, float)-y, axis=-1).max()*1000)


def rotation_matrix(r):
    return (np.isfinite(r).all() and np.max(np.abs(r@r.swapaxes(-1, -2)-np.eye(3))) < 2e-5
            and np.min(np.linalg.det(r)) > .99998)


def check_canonical(c):
    n = len(c["joints"])
    check(n >= 2 and np.shape(c["fps"]) == () and float(c["fps"]) == 30., "expected 30 Hz")
    check(np.array_equal(c["parents"], PARENTS) and np.array_equal(c["joint_names"], JOINTS),
          "unexpected skeleton")
    for k, shape in (("joints", (n, 22, 3)), ("pose_mats", (n, 22, 3, 3)),
                     ("transl", (n, 3)), ("timestamps", (n,)), ("rest_joints", (22, 3)),
                     ("betas", (10,))):
        a = np.asarray(c[k])
        check(a.shape == shape and a.dtype.kind == "f" and np.isfinite(a).all(), k)
    check(np.all(c["betas"] == 0), "target must have zero shape")
    check(np.max(np.abs(c["timestamps"]-np.arange(n)/30.)) < 1e-5, "canonical clock")
    check(rotation_matrix(c["pose_mats"]), "invalid rotation")
    fk, _ = forward_kinematics(c["pose_mats"], c["rest_joints"], PARENTS, c["transl"])
    check(max_mm(fk, c["joints"]) < .1, "inconsistent canonical FK")


def body(r, trans, rest):
    """Synthesize canonical motion fields, not source metadata or observations."""
    xyz, _ = forward_kinematics(r, rest, PARENTS, trans)
    c = dict(fps=np.array(30.), timestamps=np.arange(len(r))/30., pose_mats=r.astype(np.float32),
             joints=xyz, transl=np.asarray(trans, np.float32), rest_joints=np.asarray(rest, float),
             betas=np.zeros(10, np.float32), joint_names=np.array(JOINTS), parents=PARENTS.copy())
    check_canonical(c)
    return c


def _array(x, d):
    x = np.asarray(x, np.float64)
    check(x.ndim == 2 and x.shape[1] == d and len(x) >= 2 and np.isfinite(x).all(), f"bad {d}D")
    return x


def encode201(c):
    check_canonical(c)
    n = len(c["joints"])
    rel = c["joints"] - c["joints"][:, :1]
    return np.column_stack((c["transl"], c["pose_mats"][..., :2].reshape(n, 132),
                            rel.reshape(n, 66))).astype(np.float32)


def decode201(x, rest):
    """Authoritative rotation FK. Preserve the network's redundant XYZ discrepancy."""
    x = _array(x, 201)
    r = rot6d_to_matrix(x[:, 3:135].reshape(-1, 22, 6))
    c = body(r, x[:, :3], rest)
    c["position_residual"] = x[:, 135:].reshape(-1, 22, 3)-(c["joints"]-c["joints"][:, :1])
    return c


def yaw_matrix(a):
    s, c = np.sin(a), np.cos(a)
    h = np.zeros((len(a), 3, 3))
    h[:, 0, 0] = h[:, 2, 2] = c
    h[:, 0, 2], h[:, 2, 0], h[:, 1, 1] = s, -s, 1.
    return h


def encode272(c):
    """Match the v2 reference, preserving the otherwise discarded coordinate frame."""
    check_canonical(c)
    j, r = (c[k].astype(np.float64) for k in ("joints", "pose_mats"))
    n = len(j)
    origin = j[0, 0].copy()
    origin[1] = j[..., 1].min()
    j -= origin
    dp = np.diff(j[:, 0], axis=0)
    j[:, :, (0, 2)] -= j[:, :1, (0, 2)]
    h = yaw_matrix(-np.arctan2(r[:, 0, 0, 2], r[:, 0, 2, 2]))
    pos = (h[:, None] @ j[..., None])[..., 0].reshape(n, 66)
    r[:, 0] = h @ r[:, 0]
    x = np.zeros((n, 272), np.float32)
    x[1:, :2] = (h[:-1] @ dp[..., None])[:, [0, 2], 0]
    x[0, 2:8] = np.eye(3)[:2].ravel()
    x[1:, 2:8] = (h[1:] @ h[:-1].transpose(0, 2, 1))[:, :2, :].reshape(n-1, 6)
    x[:, 8:74] = pos
    x[1:, 74:140] = np.diff(pos, axis=0)
    x[:, 140:] = r[..., :2, :].reshape(n, 132)
    return x, dict(origin=origin, heading=h[0].copy())


def _rows(x):
    a, b = x[..., :3], x[..., 3:]
    def unit(v):
        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        check(np.min(norm) > 1e-8, "degenerate row rotation")
        return v/norm
    a = unit(a)
    b = unit(b-(b*a).sum(-1, keepdims=True)*a)
    return np.stack((a, b, np.cross(a, b)), axis=-2)


def decode272(x, rest, context=None):
    """Decode unnormalized features. Use identity origin/heading for ordinary v2 data."""
    x = _array(x, 272)
    if context is None:
        context = dict(origin=np.zeros(3), heading=np.eye(3))
    h, p = (np.array(context[k], dtype=float, copy=True) for k in ("heading", "origin"))
    check(h.shape == (3, 3) and rotation_matrix(h) and np.allclose(h[1], [0., 1., 0.])
          and p.shape == (3,) and np.isfinite(p).all(), "invalid 272 context")
    delta = _rows(x[:, 2:8])
    r = _rows(x[:, 140:].reshape(-1, 22, 6))
    local = x[:, 8:74].reshape(-1, 22, 3)
    observed = np.empty_like(local)
    for i in range(len(x)):
        p += h.T @ np.array([x[i, 0], 0., x[i, 1]])
        h = delta[i] @ h
        observed[i] = local[i] @ h + p
        r[i, 0] = h.T @ r[i, 0]
    c = body(r, observed[:, 0]-rest[0], rest)
    c["position_residual"] = observed-c["joints"]
    c["velocity_residual"] = x[1:, 74:140]-np.diff(x[:, 8:74], axis=0)
    return c
