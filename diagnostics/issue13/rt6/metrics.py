"""Offline measurements on generated frames, including the history-to-future join."""
import numpy as np

SPEED_LIMIT = 1000.
ROLES = ("shoulder", "elbow", "wrist")

def peaks(q):
    """Locations 16:22 are local shoulder, elbow and wrist rotations at 30 Hz."""
    mats = np.asarray(q, np.float64)
    if mats.ndim != 4 or mats.shape[1:] != (22,3,3) or len(mats) < 2 or not np.isfinite(mats).all():
        raise ValueError("expected last history frame and future, finite 22x3x3 rotations")
    arm = mats[:,16:22]
    delta = arm[:-1].swapaxes(-1,-2) @ arm[1:]
    cos = (np.trace(delta,axis1=-1,axis2=-2) - 1.) / 2.
    v = 30. * np.degrees(np.arccos(np.clip(cos,-1.,1.)))
    i,j = np.unravel_index(v.argmax(),v.shape)
    result = dict(peak_frame=int(i), peak_joint=int(j+16), over_steps=int(np.any(v>SPEED_LIMIT,axis=1).sum()))
    for k, role in enumerate(ROLES):
        a = v[:,2*k:2*k+2]
        result[role+"_peak"] = round(float(a.max()),6)
        result[role+"_over"] = int((a>SPEED_LIMIT).any())
    return result

def compare(prev, current):
    """Require the same denominator. A missing OOD annotation is not a success."""
    if (prev=="") != (current==""):
        raise ValueError("score coverage changed")
    if prev=="":
        return 0
    if prev not in (0,1,"0","1") or current not in (0,1,"0","1"):
        raise ValueError("expected a binary score")
    return int(current)-int(prev)

def loss_ids(left, right):
    if left.keys()!=right.keys():
        raise ValueError("unpaired samples")
    return [idx for idx in left if compare(left[idx],right[idx]) < 0]
