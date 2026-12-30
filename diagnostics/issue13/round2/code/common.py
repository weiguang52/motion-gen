import os, json, time, hashlib, sys, io
from pathlib import Path
import numpy as np

D = Path(os.environ["D"])
old = [1274257381, 1186540646, 1783588537, 862365450, 33900418]
new = [
    1 + int(hashlib.sha256(f"motion-gen/issue-013/holdout-v1/{j}".encode()).hexdigest(), 16) % 2147483646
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
for side in ("right", "left"):
    k = side[0].upper()
    prompts["A" + k] = f"A person uses their {side} arm to point to the {side}."
    prompts["B" + k] = f"A person reaches forward with their {side} hand."
    prompts["C" + k] = f"A person raises their {side} arm and points straight ahead."
    prompts["D" + k] = f"A person raises their {side} arm, points forward, then lowers the arm."
    prompts["E" + k] = f"A person extends the {side} arm to point {side}."
    prompts["H" + k] = f"A person points forward with their {side} hand."
core = {
    "nod": "nods their head gently up and down",
    "shake": "shakes their head from side to side to disagree",
    "clap": "claps their hands several times",
    "arms": "folds their arms across the chest",
    "open": "extends both arms wide to the sides",
    "shrug": "shrugs both shoulders",
    "salute": "raises their right hand in a salute",
    "point_r": "uses their right arm to point to the right",
    "point_l": "uses their left arm to point to the left",
}
for k, action in core.items():
    if not k.startswith("point"):
        prompts["K" + k] = "A person " + action + "."
    prompts["FK" + k] = "A person stays seated on the floor and " + action + "."
arms = ("C", "R", "T", "RT")
dev = [73119, 34127, 89317, 45383]
development = dev + [14191, 93433, 73397, 69433, 32749, 55411, 11987, 42011]
holdout = [
    1
    + int(hashlib.sha256(f"motion-gen/issue-013/phase-transport/confirm-v1/{j}".encode()).hexdigest(), 16)
    % 2147483646
    for j in range(10)
]
extra = "P4 P5 L4 L5 SR SL FSR FSL FTR FTL CR CL AR AL".split()
assert len(set(development + seeds + holdout)) == 32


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
            branch_base="c1213cf060ea287a74020eb75c434f523825803a",
            fps=30,
            steps=16,
            cfg=5,
            frames=[90, 180],
            old=old,
            new=new,
            prompts=prompts,
            arms=arms,
            development_seeds=development,
            extra_seeds=holdout,
            extra_prompts=extra,
            release=[0.66, 0.94],
            transport=os.environ.get("ISSUE13_TRANSPORT", "1"),
        ),
    )
    print(len(prompts), len(prompts) * len(arms) * len(seeds) * 2, new)
