"""Keep observed pelvis positions and all 22 rotations when changing FK skeleton."""
from pathlib import Path

import numpy as np
from round1.codec import check, decode201, sha256, PARENTS

STUDY = "9529572ae0c8afc65c2689c3e3e74bc72ead1792b75006c5e5b9e7396a93409b"
WOOD = "4f488cc9d0b650a816f5a8eda49eda7bc796f490e9130a6e0dec5be137d7b929"


def validate(pack, runtime):
    path = Path("scripts/gradio/static/assets/dump_wooden/j_template.bin")
    check(sha256(path) == WOOD and sha256(pack/"rest.npy") == STUDY, "unrecognized rig")
    study = np.load(pack/"rest.npy", allow_pickle=False).astype(np.float32)
    wooden = np.fromfile(path, dtype=np.float32).reshape(-1, 3)
    check(study.shape == (22, 3) and np.array_equal(runtime.rest, wooden) and
          np.array_equal(runtime.parents[:22], PARENTS), "runtime skeleton changed")
    return study, wooden[:22]


def rebase(x, source, target):
    """Map a 201-D clip at fixed world-space pelvis, without IK or joint scaling."""
    src = np.asarray(source, dtype=np.float32)
    dst = np.asarray(target, dtype=np.float32)
    check(src.shape == dst.shape == (22, 3) and np.isfinite(src).all() and np.isfinite(dst).all(),
          "invalid rig")
    y = np.array(x, dtype=np.float32, copy=True)
    check(y.ndim == 2 and y.shape[1] == 201 and np.isfinite(y).all(), "invalid sequence")
    y[:, :3] += src[0]-dst[0]
    xyz = decode201(y, dst)["joints"]
    y[:, 135:] = (xyz-xyz[:, :1]).reshape(len(x), 66)
    return y, xyz
