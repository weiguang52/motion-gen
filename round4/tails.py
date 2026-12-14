"""Recover original, uninterrupted standing tails. The approved raw reader stays private."""
from hashlib import sha256 as digest
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from round1.codec import check, sha256, body, read_npz, encode201
from round1.prepare import load_json
from round3.compose import H, episodic
from round3.metrics import norm, posture, geodesic
from .prepare import TAILS

RELEASE = "be103ecd19bdc6dad807758be47cb7ef6bd4b3274ddbccfc5835aced6be133a0"


def index_bytes(rows):
    return (json.dumps(rows, ensure_ascii=False, allow_nan=False, sort_keys=True)+"\n").encode()


def extract(row, release, reader, rest):
    """reader(row) returns the complete canonical 30 Hz take and its verified provenance.

    The caller must recompute raw_sha256 from the original recording and reproduce
    actor, source_id and source_group from its index. The previous crop, rig and
    exact final manifest provide independent checks.
    """
    info = row["quality"]
    src = row["source_provenance"]
    sid = row["sample_id"]
    check(row["kind"] == "rise" and not row["derived"] and src["split"] == "train"
          and not src["furniture"] and src["dataset"] in ("amass", "bones_seed"),
          "not an original floor rise")
    a, b = info["start"], info["end"]
    end = min(info["high"][1], info["history_end"]+180)
    check(a+H == info["history_end"] and a+H < b <= end, "invalid crop")
    entry = dict(id=sid, original=b-a-H, source_group=src["source_group"], source=src["dataset"],
                 paired=info["paired"], potential=end-a-H, first_stand=info["standing_start"]-a-H)
    if b == end:
        return entry, None
    motion, provenance = reader(row)
    check(all(src[k] == provenance[k] for k in ("raw_sha256", "source_id", "source_group", "actor")),
          "wrong original take")
    check(float(motion["fps"]) == 30. and np.allclose(motion["rest_joints"], rest, atol=1.e-6),
          "wrong rate or bones")
    f = Path(release)/row["file"]
    check(sha256(f) == row["sha256"], "altered parent")
    earlier = read_npz(f)
    for key in ("pose_mats", "transl", "joints", "source_frame_index"):
        check(np.allclose(motion[key][a:b], earlier[key], atol=1.e-6, rtol=0), "parent mismatch")
    j, rot = motion["joints"], motion["pose_mats"]
    _, high, feet, _ = posture(j)
    check(end <= len(j), "missing tail")
    for t in range(b, end):
        if (not high[t] or abs(feet[t]) > .145 or np.max(norm(j[t]-j[t-1])) > .14
                or np.max(geodesic(rot[t], rot[t-1]))*30 > 655 or j[t, 20:, 1].min() < .35
                or norm(j[t, 0]-j[b-1, 0]) > .23 or norm(j[t, 7:9]-j[b-1, 7:9]).max() > .26):
            end = t
            break
    for k in range(end, b, -1):
        u = j[k-15:k]
        if (k-info["standing_start"] < 16 or np.ptp(u[:, 0, 1]) > .048
                or norm(u[-1, 0]-u[0, 0]) > .108 or norm(u[-1, 7:9]-u[0, 7:9]).max() > .115
                or np.median(u[:, 0, 1]) < .74):
            continue
        data = BytesIO()
        c = episodic(body(rot[a:k], motion["transl"][a:k], rest))
        np.savez(data, hy=encode201(c))
        payload = data.getvalue()
        entry.update(sha256=digest(payload).hexdigest(), end=k, start=a, length=k-a-H,
                     last_frame=float(motion["source_frame_index"][k-1]), raw_sha256=src["raw_sha256"])
        return entry, payload
    return entry, None


def recover(release, destination, reader, rest):
    """Build the input to round4.prepare in an unused private directory."""
    manifest = Path(release)/"manifest.json"
    check(sha256(manifest) == RELEASE, "unexpected parent release")
    out = Path(destination)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in load_json(manifest)["records"]:
        if row["kind"] == "rise":
            meta, data = extract(row, release, reader, rest)
            if data is not None:
                (out/(meta["id"]+".npz")).write_bytes(data)
            rows.append(meta)
    raw = index_bytes(rows)
    check(digest(raw).hexdigest() == TAILS, "not the original extended recordings")
    (out/"index.json").write_bytes(raw)
