"""Independently reskin every flagged old-floor output, with its previous frame.

Use the HY environment and original WoodenMesh assets. No Y translation,
frame dropping, threshold changes or changes to model/service settings.
"""

import csv, json, os, hashlib
from pathlib import Path
import torch
import numpy as np
from hymotion.pipeline.body_model import WoodenMesh
from round12.surface import masks, summary


def load(p):
    return json.loads(p.read_text())


@torch.inference_mode()
def evaluate(entries, root):
    torch.set_num_threads(1)
    model = WoodenMesh().eval().cpu()
    selected = masks(model)
    assert [len(k) for k in selected] == [4598, 2892, 2410]
    measures = []
    for item in entries:
        if not item["deep"]:
            continue
        path = (root / item["path"]).resolve()
        assert path.is_relative_to(root.resolve())
        assert hashlib.sha256(path.read_bytes()).hexdigest() == load(path.with_suffix(".json"))["sha256"]
        with np.load(path, allow_pickle=False) as z:
            x = np.concatenate((z["prior"][-1:], z["motion"]))
        sampled = []
        for w in torch.from_numpy(x).float().split(24):
            v = model(dict(rot6d=w[:, 3:135].reshape(-1, 22, 6), trans=w[:, :3]))["vertices"][:, :, 1]
            assert v.shape == (len(w), 24256)
            sampled.append(torch.stack([v.amin(1)] + [v[:, k].amin(1) for k in selected], -1))
        y = torch.cat(sampled).numpy()
        m = summary(y[1:], y[0])
        err = abs(m["body_m"] * 100 - item["min_cm"])
        assert err < 0.002 and m["body5"] > 0
        measures.append(
            dict(
                arm=item["arm"],
                idx=item["idx"],
                min_cm=round(m["body_m"] * 100, 4),
                worker_delta_cm=round(err, 6),
                input_hand_cm=round(float(y[0, 1]) * 100, 4),
                input_foot_cm=round(float(y[0, 2]) * 100, 4),
                hand_cm=round(m["hands_m"] * 100, 4),
                foot_cm=round(m["feet_m"] * 100, 4),
                inherited_hand=int(m["hands_past"]),
                hands_frames=m["hands5"],
                feet_frames=m["feet5"],
                lowest_frame=m["body_at"],
                hand_lowest=m["hands_at"],
                body_from7=m["body_late"],
                hands_from7=m["hands_late"],
            )
        )
    return measures


def main():
    root = Path(os.environ["D"])
    entries = load(root / "floor_core" / "surface_inputs.json")
    assert len(entries) == 8064
    # The worker already records the minimum over all returned frames
    # and all vertices. This pass localizes failures to anatomy and time.
    measures = evaluate(entries, root)
    for arm in ("C", "R", "T", "RT"):
        rows = [r for r in measures if r["arm"] == arm]
        print(
            arm,
            len(rows),
            "deep / inherited / first / from7 / feet",
            sum(r["inherited_hand"] for r in rows),
            sum(r["lowest_frame"] == 0 for r in rows),
            sum(r["body_from7"] > 0 for r in rows),
            sum(r["feet_frames"] > 0 for r in rows),
            flush=True,
        )
    with (root / "penetration.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(measures[0]))
        w.writeheader()
        w.writerows(measures)


if __name__ == "__main__":
    main()
