"""Inspect the onset of historic floor failures in a compact offline viewer.

Only the first 15 generated frames, scalar extrema and a per-frame marker are
published. The previous pose and mesh vertices are never embedded.
"""

import base64
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from hymotion.pipeline.body_model import WoodenMesh
from round1.codec import decode201, PARENTS
from round12.surface import masks


def read(name):
    with (root / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@torch.inference_mode()
def onset(path, case, model, hands):
    assert path.resolve().is_relative_to(root.resolve())
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == json.loads(path.with_suffix(".json").read_text())["sha256"]
    )
    with np.load(path, allow_pickle=False) as motion:
        x = np.concatenate((motion["prior"][-1:], motion["motion"][:15]))
    assert x.shape == (16, 201)
    w = torch.tensor(x, dtype=torch.float32)
    v = model(dict(rot6d=w[:, 3:135].reshape(-1, 22, 6), trans=w[:, :3]))["vertices"]
    assert v.shape == (16, 24256, 3)
    # Draw the nearest point of the hand surface rather than the wrist centre.
    y = v[:, hands, 1]
    h = v[torch.arange(len(w)), hands[y.argmin(1)]].cpu().numpy()
    assert abs(100 * h[0, 1] - float(case["input_hand_cm"])) < 0.002
    assert abs(100 * h[1:, 1].min() - float(case["hand_cm"])) < 0.002
    assert int((h[1:, 1] < -0.05).sum()) == int(case["hands_frames"])
    assert int(h[1:, 1].argmin()) == int(case["hand_lowest"])
    rest = model.j_template[:22].cpu().numpy()
    pts = decode201(x[1:], rest)["joints"]
    axis = pts[0, 16] - pts[0, 17]
    axis[1] = 0
    axis /= np.linalg.norm(axis)
    up = [0.0, 1.0, 0.0]
    frame = np.stack([axis, up, np.cross(axis, up)], axis=1)
    origin = pts[0, 0].copy()
    origin[1] = 0
    # Quantize for review only, without changing the ground plane.
    pts = np.concatenate([pts, h[1:, None]], axis=1)
    quant = np.rint((pts - origin) @ frame * 500)
    assert quant.shape == (15, 23, 3) and np.max(np.abs(quant)) < 4000
    return dict(
        y=[round(float(z) * 100, 3) for z in h[:, 1]], pose=quant.astype(int).reshape(15, 69).tolist()
    )


@torch.inference_mode()
def previous_frame(roster, model, hands):
    """Cross-tabulate prior hand depth with whole-body failures for every floor case."""
    slots, poses, pairs = {}, [], []
    for v in roster:
        path = root / v["path"]
        assert path.resolve().is_relative_to(root.resolve())
        info = json.loads(path.with_suffix(".json").read_text())
        assert info["arm"] == v["arm"] and info["deep"] == v["deep"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"]
        code = info["source"]
        with np.load(path, allow_pickle=False) as saved:
            last = saved["prior"][-1]
        if code not in slots:
            slots[code] = len(poses)
            poses.append(last.copy())
        assert np.array_equal(poses[slots[code]], last)
        pairs.append((v, slots[code]))
    low = []
    for part in torch.tensor(np.stack(poses), dtype=torch.float32).split(24):
        mesh = model(dict(rot6d=part[:, 3:135].reshape(-1, 22, 6), trans=part[:, :3]))["vertices"]
        low.extend(mesh[:, hands, 1].amin(1).cpu().tolist())
    results = []
    for row, k in pairs:
        results.append(
            dict(
                arm=row["arm"],
                idx=row["idx"],
                history=k + 1,
                input_hand_cm=round(100 * low[k], 5),
                input_deep=int(low[k] < -0.05),
                output_deep=row["deep"],
            )
        )
    with (root / "input_state.csv").open("w", encoding="utf-8-sig", newline="") as file:
        csv_file = csv.DictWriter(file, fieldnames=list(results[0]))
        csv_file.writeheader()
        csv_file.writerows(results)
    for a in ("C", "R", "T", "RT"):
        seq = [z for z in results if z["arm"] == a]
        off = [z for z in seq if z["input_deep"]]
        fail = [z for z in seq if z["output_deep"]]
        print(
            a,
            "histories, affected, with residual",
            *(len({v["history"] for v in group}) for group in (seq, off, fail)),
            "inputs, below -5 cm, still deep, newly deep",
            len(seq),
            len(off),
            sum(z["input_deep"] for z in fail),
            sum(1 - z["input_deep"] for z in fail),
            flush=True
        )


def build():
    torch.set_num_threads(1)
    model = WoodenMesh().eval().cpu()
    hands = masks(model)[0]
    assert np.array_equal(model.parents[:22].cpu().numpy(), PARENTS)
    roster = json.loads((root / "floor_core/surface_inputs.json").read_text())
    previous_frame(roster, model, hands)
    files = {(r["arm"], r["idx"]): root / r["path"] for r in roster if r["deep"]}
    meta = {(r["arm"], int(r["idx"])): r for r in read("floor_core.csv")}
    deep = read("penetration.csv")
    assert set(files) == {(r["arm"], int(r["idx"])) for r in deep}
    by = {}
    for r in deep:
        k = (r["arm"], int(r["idx"]))
        info = meta[k]
        assert int(info["deep"]) and not int(r["feet_frames"])
        path = files[k]
        case = onset(path, r, model, hands)
        ident = (k[1], json.dumps(case), int(info["task"]), int(r["hands_frames"]))
        if ident not in by:
            by[ident] = dict(
                idx=k[1],
                arms=[],
                group=info["group"],
                action=info["action"],
                task=int(info["task"]),
                count=int(r["hands_frames"]),
                **case
            )
        by[ident]["arms"].append(k[0])
    data = dict(
        parents=[int(v) for v in PARENTS],
        records=len(deep),
        clips=sorted(by.values(), key=lambda r: (min(r["y"][1:]), r["idx"])),
    )
    payload = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
    encoded = base64.b64encode(gzip.compress(payload, mtime=0)).decode()
    view = (root / "contact.in.html").read_text()
    assert view.count("@@PAYLOAD@@") == 1
    (root / "contact.html").write_text(view.strip().replace("@@PAYLOAD@@", encoded) + "\n")
    (root / "contact.b64").write_text(encoded)
    print(len(data["clips"]), "onset reviews covering", len(deep), "measurements")


if __name__ == "__main__":
    root = Path(os.environ["D"])
    build()
