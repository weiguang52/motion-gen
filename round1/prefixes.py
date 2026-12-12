"""Materialize only the locked past. No future arrays or pseudo reference continuations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .benchmark import CASES_DIGEST, HISTORY, verify
from .codec import check, decode272, encode201, encode272, read_npz, sha256
from .prepare import reference


def materialize(dataset, frozen, native, output):
    cases, sources = verify(dataset, frozen)
    rest, _ = reference(native)
    records = {}
    for c in cases:
        records.setdefault(c["prefix_id"], []).append(c)
    check(len(records) == 40, "incorrect prefix count")
    output.mkdir(parents=True, exist_ok=False)
    report = []
    for sid, rows in sorted(records.items()):
        check(len(rows) == 15 and len({(r["prefix_sha256"], r["future_frames"]) for r in rows}) == 1,
              "unpaired cases")
        first = rows[0]
        file = dataset/"new_joint_vecs"/(first["source_id"]+".npy")
        observed = np.load(file, mmap_mode="r", allow_pickle=False)[first["start"]:first["end"]]
        x = observed.astype("<f4", copy=True)
        check(len(x) == HISTORY and hashlib.sha256(x.tobytes()).hexdigest() == first["prefix_sha256"],
              "prefix changed")
        # The first velocity/delta in a cropped vector depends on a prior frame.
        # Reset to an identity initial heading and zero offset in both arms.
        x[0, :2] = 0.
        x[0, 2:8] = np.eye(3)[:2].ravel()
        x[0, 74:140] = 0.
        body = decode272(x, rest)
        check(np.linalg.norm(body.pop("position_residual"), axis=-1).max() < .0001, "prefix FK error")
        body.pop("velocity_residual")
        a = encode201(body)
        b, context = encode272(body)
        path = output/(sid+".npz")
        with path.open("xb") as f:
            np.savez(f, **body, hy=a, v2=b, heading=context["heading"], origin=context["origin"])
        saved = read_npz(path)
        check(saved["hy"].shape == (HISTORY, 201) and saved["v2"].shape == (HISTORY, 272),
              "wrong history")
        report.append(dict(prefix_id=sid, source_group=first["group"], source_id=first["source_id"],
                           prefix_sha256=first["prefix_sha256"], sha256=sha256(path),
                           start=first["start"], end=first["end"]))
    with (output/"manifest.json").open("x", encoding="utf8") as f:
        json.dump(dict(cases_sha256=CASES_DIGEST, source_count=len(sources), records=report,
                       license_scope="noncommercial_research", split="evaluation_only"), f, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "frozen", "native", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(len(materialize(args.dataset, args.frozen, args.native, args.output)), "paired histories")
