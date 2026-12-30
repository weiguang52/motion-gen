"""Signed balance measurements. These are never available to a sampling worker."""
import numpy as np
from round1.codec import check, decode201

# Keep the schema in the same form as the JSON array used by strict replay.
LABELS = ["trunk_roll", "trunk_pitch", "pelvis_roll", "pelvis_pitch", "shoulders_cm",
          "mass_cm", "pelvis_cm", "spine_roll", "spine_pitch", "chest_roll",
          "foot_width_cm", "arm_motion_cm"]


def centre(j):
    """Segment mass proxy, 22 FK joints only. Not a force-plate or dynamics estimate."""
    v = .497*(j[..., 0, :]+j[..., 12, :])*.5+.081*j[..., 15, :]
    for a, b, mass, t in ((1, 4, .100, .433), (4, 7, .0465, .433), (7, 10, .0145, .5),
                          (16, 18, .028, .436), (18, 20, .016, .430), (20, 20, .006, .5)):
        v = v+mass*((1.-t)*j[..., a:a+2, :]+t*j[..., b:b+2, :]).sum(-2)
    return v


def axes(q):
    # Facing from the horizontal right-to-left pelvis axis, +X anatomical left.
    left = q[..., :, 0]*[1., 0., 1.]
    left /= np.maximum(np.linalg.norm(left, axis=-1, keepdims=True), 1.e-8)
    return left, np.stack([-left[..., 2], left[..., 1], left[..., 0]], -1)


def values(j, q):
    check(j.shape[-2:] == (22, 3) and q.shape == j.shape+(3,), "expected FK, local poses")
    j, q = j.astype(float), q.astype(float)
    left, forward = axes(q[:, 0])

    def side(d):
        return (left*d).sum(-1)

    def tilt(v):
        return np.rad2deg(np.arctan2(side(v), v[:, 1])), np.rad2deg(
            np.arctan2((forward*v).sum(-1), v[:, 1]))

    trunk = tilt(j[:, 12]-j[:, 0])
    pelvis = tilt(q[:, 0, :, 1])
    top = q[:, 0]@q[:, 3]@q[:, 6]@q[:, 9]
    chest = tilt(top[:, :, 1])
    centre_feet = j[:, [7, 8, 10, 11]].mean(1)
    feet = .5*(j[:, 7]+j[:, 10]-j[:, 8]-j[:, 11])
    arm = j[:, 20:22]-j[:, 9:10]
    excursion = np.linalg.norm(arm-arm[:1], axis=-1).mean(-1)
    res = np.stack((*trunk, *pelvis, 100.*(j[:, 16, 1]-j[:, 17, 1]),
                    100.*side(centre(j)-centre_feet), 100.*side(j[:, 0]-centre_feet),
                    trunk[0]-pelvis[0], trunk[1]-pelvis[1], chest[0], 100.*side(feet),
                    100.*excursion), axis=-1)
    check(np.isfinite(res).all() and len(res) > 0, "invalid measurement")
    return res


def measure(x, rest):
    c = decode201(x, rest)
    return values(c["joints"], c["pose_mats"])


def describe(a):
    check(len(a) >= 12 and a.shape[1] == len(LABELS), "balance track")
    data = dict(first=a[0], end=a[-1], tail=np.median(a[-12:], axis=0),
                bias=np.median(a, axis=0), middle=np.median(a[18:], axis=0) if len(a)>36 else a[-1],
                mae=np.abs(a).mean(0), peak=np.abs(a).max(0),
                span=np.ptp(a, axis=0), variation=np.std(a, axis=0))
    return {k: row.tolist() for k, row in data.items()}


def summary(rows):
    # One vote per clip. Do not pool frames across different durations.
    result = {}
    for key in ("end", "tail", "bias", "middle", "mae", "peak", "span", "variation"):
        vals = np.array([r[key] for r in rows])
        result[key] = dict(signed=np.median(vals, axis=0).tolist(),
                           absolute=np.percentile(abs(vals), [50, 90, 95, 99, 100], axis=0).tolist())
    return result
