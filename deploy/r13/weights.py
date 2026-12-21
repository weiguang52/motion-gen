"""R13 A checkpoint verification. Does not import torch or require a GPU."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text(encoding="utf8"))
SOURCE = HERE / CONFIG["adapter"]


def verify(path=SOURCE):
    import numpy as np
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != CONFIG["adapter_sha256"]:
        raise ValueError(f"R13 A checkpoint hash mismatch: {path}")
    with np.load(path, allow_pickle=False) as state:
        if len(state.files) != 147 or not all(np.isfinite(state[k]).all() for k in state.files):
            raise ValueError("Invalid adapter tensors")
    return data


def restore(target):
    """Install only if absent, with an atomic no-replace link on the target FS."""
    data = verify()
    if target.exists():
        verify(target)
        return
    with tempfile.NamedTemporaryFile(dir=target.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.link(tmp.name, target)
    verify(target)


if __name__ == "__main__":
    verify()
    print("Verified R13 A", CONFIG["adapter_sha256"])
