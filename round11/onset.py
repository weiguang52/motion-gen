"""Per-response, native-rig shoulder checks at the seam, inside the onset and beyond."""
import numpy as np

from round1.codec import PARENTS, check, decode201
from round3.metrics import geodesic

RATE = 30.
LIMIT = 1000.  # Keep the original R10 diagnostic, not a robot constraint.


def metrics(q, j):
    """Last two history frames then future. Indices refer to zero-based landing frames."""
    check(q.shape == (len(j), 22, 3, 3) and j.shape == (len(j), 22, 3)
          and len(j) > 26 and np.isfinite(q).all() and np.isfinite(j).all(), "bad onset inputs")
    q, j = q.astype(float), j.astype(float)
    arm = q[:, 16:18]
    parent = [q[:, 0]]
    for i in range(1, 18):
        parent.append(parent[int(PARENTS[i])] @ q[:, i])
    absolute = np.stack(parent[16:18], 1)
    step = geodesic(arm[1:], arm[:-1])*RATE
    world = geodesic(absolute[1:], absolute[:-1])*RATE
    wrist = np.linalg.norm(np.diff(j[:, 20:22], axis=0), axis=-1)*100.
    dv = np.abs(np.diff(step, axis=0))
    # step[0]=last history increment, step[1]=seam, step[2]=first internal step.
    v = step[2:]
    t, s = np.unravel_index(np.argmax(v), v.shape)
    return dict(join=float(step[1].max()), onset=float(v[:14].max()), release=float(v[:23].max()),
                later=float(v[23:].max()), peak=float(v[t, s]), frame=int(t+1), joint=int(s+16),
                global_onset=float(world[2:25].max()), change=float(dv[1:24].max()),
                wrist_cm=float(wrist[2:25].max()), at_peak_cm=float(wrist[2+t, s]),
                start_cm=float(wrist[1].max()), end=float(v[-1].max()))


def observe(hy, rest):
    c = decode201(hy, rest)
    return metrics(c["pose_mats"][18:], c["joints"][18:])


def stats(rows):
    check(len(rows) > 0, "no shoulder evidence")
    summary = {}
    for k in ("join", "onset", "release", "later", "peak", "global_onset", "change",
              "wrist_cm", "at_peak_cm", "start_cm"):
        a = np.array([r[k] for r in rows])
        check(np.isfinite(a).all(), "invalid metric")
        summary[k] = np.round(np.percentile(a, [50, 95, 99, 100]), 3).tolist()
        if k in ("join", "onset", "release", "later", "peak"):
            summary[k+"_events"] = int((a > LIMIT).sum())
    return dict(n=len(rows), **summary)
