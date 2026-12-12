"""Offline training augmentation. Never use these targets as evaluation references."""
import numpy as np
from scipy.spatial.transform import Rotation
from round1.codec import body, check, encode201, encode272, yaw_matrix

PARTS = {"head": (12, 15), "left_arm": (13, 16, 18, 20), "right_arm": (14, 17, 19, 21)}
H = 20
VERBS = {
    "wave_r": ("waves with the right hand", "raises the right hand and waves it"),
    "wave_l": ("waves with the left hand", "raises the left hand and waves it"),
    "point_r": ("extends the right arm to point right", "points out to their right"),
    "point_l": ("extends the left arm to point left", "points out to their left"),
    "shake": ("shakes the head horizontally", "shakes their head no"),
    "nod": ("nods in agreement", "nods their head up and down"),
    "shrug": ("shrugs their shoulders", "raises and lowers both shoulders"),
    "arms": ("crosses their arms in front of the chest", "folds both arms"),
    "open": ("spreads both arms wide", "extends both arms out to either side"),
    "clap": ("claps both hands", "claps in front of their chest"),
}


def episodic(c):
    """Create a heading frame using the first observed root only. No future extrema."""
    r = c["pose_mats"].astype(float)
    p = c["transl"] + c["rest_joints"][0]
    h = yaw_matrix(np.array([-np.arctan2(r[0, 0, 0, 2], r[0, 0, 2, 2])]))[0]
    p = (p-p[0]*np.array([1., 0., 1.])) @ h.T
    r[:, 0] = h @ r[:, 0]
    return body(r, p-c["rest_joints"][0], c["rest_joints"])


def features(c, history):
    """A continuation's 272 origin is fitted to history, never to the future."""
    x, ctx = encode272(c)
    if history:
        observed = body(c["pose_mats"][:history], c["transl"][:history], c["rest_joints"])
        past, prev = encode272(observed)
        x[:, 9:74:3] += ctx["origin"][1]-prev["origin"][1]
        x[:history] = past
    return {"hy": encode201(c), "v2": x}


def redact(local, parts):
    ids, pose = local["joint_ids"], local["pose_mats"]
    check(bool(parts) and np.array_equal(ids, sorted(j for p in parts for j in PARTS[p]))
          and pose.shape[1:] == (len(ids), 3, 3), "local mask")
    dest = np.zeros((len(pose), 22, 3, 3), np.float32)
    dest[:, ids] = pose
    out = {"hy": np.zeros((len(pose), 201), np.float32),
           "v2": np.zeros((len(pose), 272), np.float32)}
    out["hy"][:, 3:135] = dest[..., :2].reshape(len(pose), -1)
    out["v2"][:, 140:] = dest[..., :2, :].reshape(len(pose), -1)
    return out


def branch(parent, n, donor=None):
    """Copy the 20 actual frames. A quiet counterfactual holds the endpoint.
    Only an approved relative rotation track may override the future.
    """
    check(n >= 30 and len(parent["pose_mats"]) > H, "history")
    idx = np.minimum(np.arange(n+H), H-1)
    r = parent["pose_mats"][idx].astype(float)
    if donor is not None:
        ids = donor["joint_ids"]
        a = donor["pose_mats"].astype(float)
        check(set(ids) <= {j for v in PARTS.values() for j in v} and len(ids) == len(set(ids)),
              "lower body donor")
        onset = n - len(a)
        check(10 <= onset <= 30, "onset duration")
        # Geodesic interpolation is part of training target construction only.
        m = r[H-1, ids]
        rv = Rotation.from_matrix(a[0] @ m.transpose(0, 2, 1)).as_rotvec()
        t = np.arange(1, onset+1) / (onset+1)
        v = (t*t*(3.-2.*t))[:, None, None] * rv[None]
        r[H:H+onset, ids] = Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(
            onset, len(ids), 3, 3) @ m
        r[H+onset:, ids] = a
    return body(r, parent["transl"][idx], parent["rest_joints"])


def _point_segment(p, a, b):
    v = b-a
    s = np.clip(((p-a)*v).sum(-1) / np.maximum((v*v).sum(-1), 1e-9), 0., 1.)
    return np.linalg.norm(p-a-s[..., None]*v, axis=-1)


def safe_frames(c, parts):
    """Coarse geometry veto, not a contact or collision guarantee."""
    j = c["joints"][H:].astype(float)
    ids = [i for i, p in enumerate(("left_arm", "right_arm")) if p in parts]
    moved = [15] if not ids else [20+i for i in ids]
    safe = j[:, moved, 1].min(axis=1) >= .075
    speed = np.linalg.norm(np.diff(c["joints"][H-1:, moved], axis=0), axis=-1)
    safe &= speed.max(axis=1) <= .17
    r = c["pose_mats"][H-1:].astype(float)
    d = np.arccos(np.clip(((r[1:]*r[:-1]).sum((-1, -2))-1.)*.5, -1., 1.))
    safe &= np.degrees(d).max(1)*30 <= 740.
    for i in ids:
        wrist = j[:, 20+i]
        safe &= _point_segment(wrist, j[:, 3], j[:, 12]) >= .07
        for a, b in ((1, 4), (2, 5), (4, 7), (5, 8)):
            for point in (wrist, .5*(wrist+j[:, 18+i])):
                safe &= _point_segment(point, j[:, a], j[:, b]) >= .055
    return safe


def compatible(c, parts):
    return bool(safe_frames(c, parts).all())


def fit(parent, local, parts, action):
    """Retain only contiguous clear intervals of the donor. Reject an unsafe approach.
    Shrugs transfer relative clavicle motion; never drag hanging arms through the legs.
    """
    from .metrics import runs, expression
    ids = local["joint_ids"]
    pose = local["pose_mats"].astype(float)
    if action == "shrug":
        mask = np.isin(ids, [13, 14])
        ids, pose = ids[mask], pose[:, mask]
        pose = (pose @ pose[:1].swapaxes(-1, -2)) @ parent["pose_mats"][H-1, ids]
    data = dict(joint_ids=ids, pose_mats=pose)
    lead = 18
    full = branch(parent, len(pose)+lead, data)
    free = safe_frames(full, parts)
    for start, end in sorted(runs(free[lead:]), key=lambda p: p[0]-p[1]):
        if end-start < 22:
            continue
        data["pose_mats"] = pose[start:end]
        if start == 0 and end == len(pose):
            v, ok = full, free.all()
        else:
            v = branch(parent, end-start+lead, data)
            ok = compatible(v, parts)
        if not ok:
            continue
        j, r = v["joints"][H:], v["pose_mats"][H:]
        if not expression(j, r, action):
            continue
        if action.endswith(("_r", "_l")):
            other = action[:-1]+("l" if action.endswith("_r") else "r")
            if expression(j, r, other):
                continue
        return v, dict(lead=lead, first=int(start), end=int(end),
                       clavicle_delta=(action == "shrug"))
    return None, None
