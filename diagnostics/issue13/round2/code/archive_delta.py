"""Compare the new frozen replay to the original December restart on the same rig."""

import json
import os
from pathlib import Path
import numpy as np
from floor_core import D, roster, files, lg, h
from round1.codec import decode201
from paired import read
from score_base import csvout


def audit(support):
    tag = "round13_replay_support_20261214" if support else "round13_issue10_20261214"
    root = Path(os.environ["O"]) / tag
    archived = root / "restart" / lg.role
    locked = (
        "5d2b978212ceb456020c8e3123d37adaecac4ce11bae09c2c1a4e6d79f4eb208"
        if support
        else "ca9afa460c792b7eee4009ad5602597b2f6c3ec60d022354a65ed8971c2a1d56"
    )
    assert h(archived / "responses.json") == locked
    meta = json.loads((archived / "responses.json").read_text())
    code = meta["identity"]["controller"]
    assert lg.adapter == meta["identity"]["adapter"] and meta["identity"]["slots"] == 200
    changes = {k for k, v in code.items() if h(Path(os.environ["M"]) / "round13" / (k + ".py")) != v}
    assert changes == (set() if support else {"entry", "field", "transfer"})
    if support:
        targets = root / ("floor_" + lg.role + ".json")
        geometry = root / ("floor_mesh_" + lg.role + ".json")
        assert h(targets) == "30df8317ccea3916daa815f04fb9913fc3368889ceea6db22b51ced5a6a78308"
        assert h(geometry) == "f78180d541ca023b807fd7fd78e1a587a70a7b5b88c2eeb17ecec28e6f5d1ce0"
        assert (
            h(geometry.with_suffix(".npz"))
            == "e904b3cb747fa7c2840707e9e5b99456dc7f7e9a7f88dc9d8647c94e78390673"
        )
        metrics = json.loads(targets.read_text())["rows"]
        mesh = json.loads(geometry.read_text())["cases"]
    print("Comparing frozen C against", tag)
    core = {int(t["idx"]): t for t in read("floor_core.csv") if t["arm"] == "C"}
    result = []
    for i, item in enumerate(roster(), 1):
        r = core[i]
        case = item["case_id"]
        if support:
            assert int(metrics[case]["after"]["ok"]) == int(r["reference"])
            assert int(mesh[case]["body5"] > 0) == int(r["reference_deep"])
            r["archived_min_cm"] = 100 * mesh[case]["body_m"]
        ref = archived / "motions" / (case + ".npz")
        assert h(ref) == meta["rows"][case]["sha"]
        cur, log = files("C", item)
        assert h(cur) == json.loads(log.read_text())["sha256"]
        with np.load(ref, allow_pickle=False) as prior, np.load(cur, allow_pickle=False) as current:
            assert np.array_equal(prior["rest"], lg.display)
            assert prior["native"].shape == current["motion"].shape == (item["n"], 201)
            a = np.concatenate((prior["past"], prior["native"]))
            b = np.concatenate((current["prior"], current["motion"]))
            x, y = [decode201(u, lg.display)["joints"].astype(float) for u in (a, b)]
            diff = np.linalg.norm(x - y, axis=2) * 1000
            before = diff[:20]
            after = diff[20:]
            joint = int(np.unravel_index(after.argmax(), after.shape)[1])
        result.append(
            dict(
                idx=i,
                group=r["group"],
                action=r["action"],
                turn=r["turn"],
                frames=item["n"],
                input_max_mm=round(before.max(), 6),
                output_max_mm=round(after.max(), 6),
                mean_mm=round(after.mean(), 6),
                peak_joint=joint,
                peak_frame=int(after.max(1).argmax()),
                absolute_mesh_min_delta_cm=round(
                    abs(float(r["min_cm"]) - float(r["archived_min_cm"])), 5
                ),
                changed_task=int(r["task"] != r["reference"]),
                changed_deep=int(r["deep"] != r["reference_deep"]),
            )
        )
    csvout("support_delta.csv" if support else "archive_delta.csv", result)
    for g in [None, "primary", "swap", "novel", "turns", "stability", "crossed"]:
        v = [t for t in result if g in (None, t["group"])]
        z = np.array([t["output_max_mm"] for t in v])
        print(
            g,
            len(v),
            "max errors at p50 / p95 / max",
            np.round(np.percentile(z, [50, 95, 100]), 5),
            "over 0.1, 1, 10, 50, 100 mm",
            *(int((z > k).sum()) for k in [0.1, 1, 10, 50, 100])
        )
    print("largest", max(result, key=lambda r: r["output_max_mm"]))


if __name__ == "__main__":
    audit(False)
    audit(True)
