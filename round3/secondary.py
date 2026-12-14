"""Serialize scalar measurements before creating an immutable supplemental result."""
import json
import numpy as np


def _scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"unknown measurement type: {type(value).__name__}")


def write(path, value):
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, default=_scalar, indent=2)
    with path.open("x", encoding="utf-8") as f:
        f.write(data)
