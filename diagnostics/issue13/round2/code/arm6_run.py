"""Optional post-hoc elbow/wrist sensitivity study, in independent run folders.

Uses the original locked driver, detector, outputs and arm names. The worker in
the arm6 variants differs only in the metric that parameterizes one arm path.
"""

import fcntl
import runpy
from common import *
import common as config

TARGETS = "P4 P5 L4 L5 FTR FTL DR DL".split()
EXTRA = [q for q in TARGETS if q in extra]
FRESH = [
    1
    + int(hashlib.sha256(f"motion-gen/issue-013/arm6/fresh-v1/{j}".encode()).hexdigest(), 16) % 2147483646
    for j in range(10)
]
assert len(set(development + seeds + holdout + FRESH)) == 42

# Explicit source delta. Keep the executable SHA of the original four-way
# comparison reproducible and avoid any change to its transport.py.
OLD = """    # The maximum of the two shoulder arcs bounds both. Elbows/wrists use
    # the same interpolation times, preserving inter-joint coordination.
    motion = a[:, 1:, :2]
    step = log_shortest(a[:, :-1, :2].transpose(-1, -2) @ motion).norm(dim=-1).amax(-1)
"""
NEW = """    # The same progress coordinate now covers all three joint pairs.
    # 21 degrees per frame at a shoulder, 30 at an elbow or wrist.
    distance = log_shortest(a[:, :-1].transpose(-1, -2) @ a[:, 1:]).norm(dim=-1)
    ratio = a.new_tensor([1., 1., .7, .7, .7, .7])
    step = (distance * ratio).amax(-1)
"""


def protect(path, content):
    if path.exists():
        assert not path.is_symlink() and path.read_text() == content, path
    else:
        with path.open("x", encoding="utf-8") as f:
            f.write(content)


def prepare(kind):
    assert kind in ("matched", "fresh", "control")
    dest = D / "arm6" / kind
    for path in ("raw", "logs", "tmp/mpl", "tele"):
        (dest / path).mkdir(parents=True, exist_ok=True)
    guard = kind != "control"
    match = kind == "matched"
    for name0 in ("entry", "policy", "common", "driver", "score_base", "audit", "transport", "legacy"):
        source = (D / (name0 + ".py")).read_text()
        if name0 == "transport" and guard:
            assert source.count(OLD) == 1
            source = source.replace(OLD, NEW)
        protect(dest / (name0 + ".py"), source)
    plan = dict(
        metric="arm6" if guard else "shoulders",
        transport="1",
        frames=[90, 180],
        match=match,
        arms=["T", "RT"] if guard else list(arms),
        thresholds_deg_per_frame=[21, 30, 30] if guard else [21, None, None],
        prompts={k: prompts[k] for k in TARGETS},
        seeds=seeds if match else FRESH,
        extra_prompts=EXTRA if match else [],
        extra_seeds=holdout if match else [],
        source_sha256=hashlib.sha256((D / "arm6_run.py").read_bytes()).hexdigest(),
    )
    protect(dest / "plan.json", json.dumps(plan, ensure_ascii=False, indent=2))
    return dest, plan


def env(dest):
    os.environ.update(
        D=str(dest),
        TMPDIR=str(dest / "tmp"),
        MPLCONFIGDIR=str(dest / "tmp/mpl"),
        ISSUE13_TRANSPORT="1",
        PREV="",
    )
    os.environ.pop("WAVE_TEST_MODE", None)


def run(kind):
    dest, plan = prepare(kind)
    env(dest)
    config.D = dest
    config.prompts = plan["prompts"]
    config.seeds = plan["seeds"]
    config.extra = plan["extra_prompts"]
    config.holdout = plan["extra_seeds"]
    config.arms = tuple(plan["arms"])
    sys.argv = [str(dest / "driver.py"), "both" if plan["match"] else "formal"]
    runpy.run_path(sys.argv[0], run_name="__main__")


def test():
    dest, _ = prepare("matched")
    for name0 in ["fresh", "control"]:
        prepare(name0)
    from importlib.util import spec_from_file_location, module_from_spec
    import torch
    from transport import rotation, bounded

    spec = spec_from_file_location("transport_arm6", dest / "transport.py")
    arm6 = module_from_spec(spec)
    spec.loader.exec_module(arm6)
    for joint in range(16, 22):
        for f in (90, 180):
            v = torch.zeros(1, f, 22, 3)
            v[:, f // 2 :, joint, 1] = 2.87
            m = rotation(v)
            n, yes = torch.tensor([f]), torch.tensor([True])
            q = arm6.bounded(m, n, yes)
            if joint >= 18:
                assert torch.equal(bounded(m, n, yes), m)
            assert torch.equal(arm6.bounded(m, n, ~yes), m)
            assert torch.equal(q[:, :18], m[:, :18]) and torch.equal(q[:, -1], m[:, -1])
            assert torch.equal(q[:, :, :16], m[:, :, :16])
            delta = arm6.log_shortest(q[:, :-1, joint].transpose(-1, -2) @ q[:, 1:, joint])
            assert float(delta.norm(dim=-1).max()) * 180 / np.pi <= (21 if joint < 18 else 30) + 0.001
            assert abs(float(delta[:, :, 1].sum()) - 2.87) < 1.0e-4
            assert torch.isfinite(q).all()
    print(
        "Arm6: checked six joints at two durations, endpoints, switch, b18 and all other joints.", FRESH
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        mutex = (D / "run.lock").open("a")
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(sys.argv[1])
