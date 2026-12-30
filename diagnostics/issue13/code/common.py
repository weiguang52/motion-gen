import os, json, time, hashlib, sys, io
from pathlib import Path
import numpy as np

D = Path(os.environ["D"])
old = [1274257381, 1186540646, 1783588537, 862365450, 33900418]
new = [
    1
    + int(hashlib.sha256(f"motion-gen/issue-013/holdout-v1/{j}".encode()).hexdigest(), 16)
    % 2147483646
    for j in range(5)
]
seeds = old + new
assert len(set(seeds)) == 10
P = [
    "a person waves their right hand in greeting.",
    "a person raises their right hand and waves hello.",
    "a person bends their right elbow and waves their hand from side to side.",
    "a person waves their right hand twice, then lowers it.",
    "a person raises the right arm forward and waves the right hand side to side twice, then lowers the arm back down",
]
prompts = {"P" + str(i + 1): p for i, p in enumerate(P)}
prompts.update({"L" + str(i + 1): p.replace("right", "left") for i, p in enumerate(P)})
for side in ("right", "left"):
    k = side[0].upper()
    prompts["S" + k] = f"a person keeps waving their {side} hand continuously throughout the clip."
    prompts["G" + k] = f"A person waves the {side} hand back and forth in greeting."
    prompts["FS" + k] = (
        f"a person stays seated on the floor and keeps waving their {side} hand continuously throughout the clip."
    )
    prompts["FG" + k] = (
        f"A person stays seated on the floor and waves the {side} hand back and forth in greeting."
    )
    prompts["FT" + k] = (
        f"a person stays seated on the floor and waves their {side} hand twice, then lowers it."
    )
arms = {"A": None, "B": 0.0, "C": 1.0, "D30": 0.3, "D50": 0.5}


def name(arm, q, n, seed):
    return f"{arm}_{q}_{n}_{seed}"


def write(p, obj):
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2))


def check(buf, q, n, seed):
    assert buf[:6] == b"\x93NUMPY"
    d = np.load(io.BytesIO(buf), allow_pickle=True).item()
    a = d["segment_meta"][0]
    assert (
        d["text"] == [[prompts[q]]]
        and d["fps"] == 30
        and a["seed"] == seed
        and a["sampling_steps"] == 16
        and a["guidance_scale"] == 5
    )
    assert d["motion"].shape == (1, 22, 3, n) and np.isfinite(d["motion"]).all()
    return d


if __name__ == "__main__":
    write(
        D / "plan.json",
        dict(
            source="c77c2a39f81efa7268caf18a783f95c94760f3d7",
            base="f993bfa32dbf453e10275c10c3e024748cb0f335",
            fps=30,
            steps=16,
            cfg=5,
            frames=[90, 180],
            old=old,
            new=new,
            prompts=prompts,
            arms=arms,
            criteria="frozen #198 high wrist >= -15 cm, longest segment, 5 frame smoothed shoulder-axis excursions >= 8 cm, >=3 legs; end <= -35 cm. Add 6/10 cm sensitivity. Lowering commanded on P4 P5 L4 L5 FT. Side leakage and final third sustain reported separately.",
        ),
    )
    print(len(prompts), new)
