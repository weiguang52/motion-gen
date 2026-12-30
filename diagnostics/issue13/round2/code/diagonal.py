"""Pair all changed old-core outputs after checking the two equivalence classes."""

import base64
import gzip
import json

import numpy as np

from common import D
from floor_core import lg, files, roster, h, evaluate
from pack import shape
from round1.codec import decode201
from score_base import csvout


def detail(idx, item, a, expected):
    path, meta = files(a, item)
    assert h(path) == expected["sha256"] and json.loads(meta.read_text()) == expected
    with np.load(path, allow_pickle=False) as src:
        x = src["motion"]
        history = src["prior"]
    result = evaluate(np.concatenate((history, x)), item["item"], lg.display, "novel")
    native = decode201(x, lg.display)
    joints = native["joints"].astype(float)
    rot = native["pose_mats"]
    packet = dict(
        motion=joints.transpose(1, 2, 0)[None], local_rot_mats=rot[None], global_orient=rot[None, :, 0]
    )
    view, _, _ = shape(packet, len(x))
    # Auxiliary frame selector, separate from the formal chest-relative test.
    left = joints[:, 16] - joints[:, 17]
    left[:, 1] = 0
    left /= np.linalg.norm(left, axis=1)[:, None]
    delta = joints[:, 20] - joints[:, 16]
    horizontal = (delta * left).sum(axis=1)
    vertical = delta[:, 1]
    peak = int(np.minimum(horizontal, vertical).argmax())
    row = dict(
        idx=idx,
        arm=a,
        seconds=len(x) // 30,
        peak_frame=peak,
        left=round(100 * horizontal[peak], 3),
        up=round(100 * vertical[peak], 3),
        task=int(result["continuous_success"]),
        **{k: expected[k] for k in ("deep", "seam_fail", "shoulder_fail", "shoulder_deg_s")}
    )
    return row, view


def main():
    data = []
    rows = []
    for idx, item in enumerate(roster(), 1):
        if item["item"]["action"] != "diagonal":
            continue
        assert item["group"] == "novel" and item["turn"] == 1
        arms = ["C", "T", "RT", "R"]
        records = {a: json.loads(files(a, item)[1].read_text()) for a in arms}
        assert len({r["source"] for r in records.values()}) == 1
        shapes, metrics = [], []
        for a, b in [("C", "T"), ("RT", "R")]:
            result, view = detail(idx, item, a, records[a])
            other, test = detail(idx, item, b, records[b])
            assert test == view and records[a]["motion"] == records[b]["motion"]
            assert result["task"] == other["task"]
            metrics.append(result)
            shapes.append(view)
        assert records["C"]["motion"] != records["RT"]["motion"]
        before, after = [r["task"] for r in metrics]
        label = {(0, 0): "两版均未过", (0, 1): "校准后通过", (1, 0): "校准后未过", (1, 1): "两版均通过"}
        data.append(
            dict(
                idx=idx,
                text=item["text"],
                n=item["n"],
                rows=metrics,
                points=shapes,
                outcome=label[before, after],
            )
        )
        rows.extend(metrics)
    assert len(data) == 32 and len(rows) == 64
    data.sort(key=lambda v: (v["rows"][1]["task"], v["rows"][0]["task"], v["idx"]))
    csvout("diagonal.csv", rows)
    b = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    payload = base64.b64encode(gzip.compress(b, mtime=0)).decode()
    template = (D / "viewer.in.html").read_text()
    page = (D / "diagonal.in.html").read_text()
    for k, p in dict(
        STYLE=template.split("<style>")[1].split("</style>")[0],
        DRAW="function skel(" + template.split("function skel(")[1].split("function row(")[0],
        CONTROLS=template.split('<section class="bar controls">')[1].split("</section>")[0],
        PAYLOAD=payload,
    ).items():
        assert page.count("@@" + k + "@@") == 1
        page = page.replace("@@" + k + "@@", p)
    (D / "diagonal.html").write_text(page.rstrip() + "\n")
    (D / "diagonal.b64").write_text(payload)
    for a in ["C", "RT"]:
        print(a, sum(r["task"] for r in rows if r["arm"] == a), "of", len(data))
    print(
        "paired examples",
        len(data),
        "first",
        data[0]["idx"],
        "bytes",
        (D / "diagonal.html").stat().st_size,
    )


if __name__ == "__main__":
    main()
