"""Paired offline 30 Hz kinematic audit using the existing video project's Pink solver.

Read-only inputs and aggregate diagnostics only. No middleware, network calls,
robot trajectories or actuator commands. Pin solver + URDF by content.
"""
import argparse
from contextlib import redirect_stdout
import io
from multiprocessing import get_context
import os
from pathlib import Path
import time

import numpy as np

from round1.codec import check, decode201, sha256
from round3.protocol import load_json, write
from round4.baselines import datasets
from round5.clean import project
from round5.rig import rebase
from .config import output, SEEDS, code_id

LOCK = {
    "ik_redirection_npy.py": "bb1bd97978f2454c7c3316d1da983cb6b26a907464c359bae4b25f7250a8eb42",
    "ik_motion_input.py": "64279bb76d8ff7ea701d7eda9980de520388eceabfadc42762d2ba51b253e822",
    "data/urdf/Assembly.urdf": "852df071ed15cc0d6bf34042f2122b5064c1f071f15a39012af0e22c50937ddb",
}
H = 20
FPS = 30
PAIR = ("left_wrist", "right_wrist", "left_ankle", "right_ankle")
PAST = {}


def open_solver():
    root = Path(os.environ["PINK_REPO"]).resolve()
    for name, digest in LOCK.items():
        check(sha256(root/name) == digest, "unverified IK file: "+name)
    import ik_redirection_npy as solver
    import ik_motion_input as inputs
    import pinocchio as pin
    for mod in (solver, inputs):
        check(Path(mod.__file__).resolve() == root/(mod.__name__+".py"), "wrong IK module")

    class Observe(solver.H1PinkSolver):
        def _limit_target_speed(self, target, dt):
            limited = super()._limit_target_speed(target, dt)
            self.requested.append([target[self.smpl_indices[k]].copy() for k in PAIR])
            self.limited.append([limited[k].copy() for k in PAIR])
            return limited

        def _solve_ik(self, *args):
            self.requested, self.limited = [], []
            self.raw, vis = super()._solve_ik(*args)
            return self.raw, vis

        def fk_for_output(self, named):
            # Evaluate actual angle outputs, after filtering, ankle changes and interpolation.
            m = self.model
            data = m.createData()
            table = {key: m.getFrameId(link) for link, key in solver.H1Config.TRACKING_PAIRS}
            check(all(table[k] < m.nframes for k in PAIR), "missing FK frame")
            pos = []
            q = self.q_ref.copy()
            for value in named:
                q[self.idx] = value
                pin.framesForwardKinematics(m, data, q)
                pos.append([data.oMf[table[k]].translation.copy() for k in PAIR])
            return np.array(pos)

    old = Path.cwd()
    try:
        os.chdir(root)
        bot = Observe(str(root/"data/urdf/Assembly.urdf"))
    finally:
        os.chdir(old)
    names = solver.H1Config.H1_JOINT_NAMES
    m = bot.model
    check(len(names) == 28 and all(m.existJointName(k) for k in names), "wrong robot")
    joints = [m.joints[m.getJointId(k)] for k in names]
    bot.idx = [j.idx_q for j in joints]
    bot.limits = solver.H1Config.JOINT_LIMITS.astype(float)
    bot.caps = np.array([m.velocityLimit[j.idx_v] for j in joints])
    check(len(set(bot.idx)) == 28 and np.isfinite(bot.caps).all() and (bot.caps > 0).all(),
          "missing velocity limits")
    bot.names = names
    return bot


def limits(named, hz, bot):
    # Exclude the known history, retain the step from its last frame.
    i = (H-1)*(hz//FPS)
    q = named[i:]
    v = np.abs(np.diff(q, axis=0))*hz
    over = np.maximum(bot.limits[:, 0]-q[1:], q[1:]-bot.limits[:, 1])
    mask = v > bot.caps + 1.e-5
    return dict(peak=float(np.rad2deg(v.max())), seam=float(np.rad2deg(v[0].max())),
                worst_deg=max(0., float(np.rad2deg(over.max()))),
                outside=int((over > 1.e-5).any(1).sum()), speed=int(mask.any(1).sum()), steps=len(v),
                by_axis=mask.sum(0).tolist(), maximum=float((v/bot.caps).max()))


def evaluate_one(task):
    role, root, clip, checksum, pid, kind, frames = task
    path = root/"motions"/(clip+".npz")
    h = PAST[pid]
    check(sha256(path) == checksum, "IK input hash mismatch")
    with np.load(path, allow_pickle=False) as file:
        rest, x = file["rest"], file["native"]
    history, _ = rebase(h["hy"], h["rest_joints"], rest)
    motion = decode201(np.concatenate([history, x]), rest)
    j, q = motion["joints"], motion["pose_mats"]
    # Same head convention as ik_motion_input.load_motion_input.
    n = H+frames
    check(j.shape == (n, 22, 3) and q.shape == (n, 22, 3, 3), "bad FK")
    times = np.arange(n)/float(FPS)
    with redirect_stdout(io.StringIO()):
        bot = open_solver()
        ans = bot.process_motion(j, q[:, 12] @ q[:, 15], fps=FPS, timestamps=times)
    dof = ans["dof"]
    raw = bot.raw[:, bot.idx]
    check(ans["input_fps"] == FPS and ans["fps"] == 90 and ans["input_frames"] == n
          and dof.shape == ((n-1)*3+1, 28) and raw.shape == (n, 28)
          and np.isfinite(dof).all() and np.isfinite(raw).all()
          and np.allclose(ans["timestamps"][::3], times, atol=1.e-10, rtol=0), "time or DOF mismatch")
    target = np.array(bot.requested)[H:]
    limited = np.array(bot.limited)[H:]
    final = bot.fk_for_output(dof[::3][H:])
    err = np.linalg.norm(final-target, axis=-1)*1000.
    err_limited = np.linalg.norm(final-limited, axis=-1)*1000.
    check(err.shape == (frames, 4) and np.isfinite(err+err_limited).all(), "bad FK residual")
    return role, clip, dict(kind=kind, frames=frames, input_sha256=checksum,
                raw=limits(raw, 30, bot), out=limits(dof, 90, bot),
                hand_mm=float(err[:, :2].mean()), ankle_mm=float(err[:, 2:].mean()),
                hand_limited_mm=float(err_limited[:, :2].mean()),
                ankle_limited_mm=float(err_limited[:, 2:].mean()),
                clipped_steps=int((np.abs(limited-target)>1.e-6).any((1, 2)).sum()))


def summary(group, names):
    out = dict(n=len(group), frames=sum(x["frames"] for x in group))
    for attr in ("hand_mm", "ankle_mm", "hand_limited_mm", "ankle_limited_mm"):
        out[attr] = np.percentile([x[attr] for x in group], [50, 95, 100]).tolist()
    for rate in ("raw", "out"):
        items = [x[rate] for x in group]
        by_axis = np.sum([x["by_axis"] for x in items], axis=0)
        rec = {name: int(v) for name, v in zip(names, by_axis)}
        out[rate] = dict(
            peak=np.percentile([x["peak"] for x in items], [50, 95, 100]).tolist(),
            seam=np.percentile([x["seam"] for x in items], [50, 95, 100]).tolist(),
            over_740=sum(x["peak"] > 740 for x in items),
            angle_clips=sum(x["outside"] > 0 for x in items),
            angle_steps=sum(x["outside"] for x in items),
            angle_max_deg=max(x["worst_deg"] for x in items),
            rate_clips=sum(x["speed"] > 0 for x in items),
            rate_steps=sum(x["speed"] for x in items),
            steps=sum(x["steps"] for x in items),
            max_ratio=max(x["maximum"] for x in items),
            rate_by_axis=dict(sorted(rec.items(), key=lambda p: -p[1])))
    return out


def run(seed, workers, probe):
    global PAST
    root = output()
    if seed:
        check(load_json(root/str(seed)/"decision.json")["passed"], "gate not met")
    check(load_json(root/str(SEEDS[0])/"decision.json")["passed"], "primary gate required")
    role = "r6_"+str(seed) if seed else "r5_4k"
    out = root/"ik"/(role+("_probe" if probe else "")+".json")
    out.parent.mkdir(exist_ok=True)
    check(not out.exists(), "keep previous evidence")
    runs = root/str(seed)/"http" if seed else project()
    folder = runs/"anchored"/role
    meta = load_json(folder/"serialized.json")
    check(meta["variant"] == role and len(meta["sha256"]) == 600, "wrong comparison")
    sets, PAST = datasets()
    tasks = [(role, folder, r["case_id"], meta["sha256"][r["case_id"]], r["prefix_id"],
              r["condition"], r["future_frames"]) for r in sets["primary"]
             if r["prefix_id"] and (not probe or (r["prefix_id"] in ("P01","P02") and r["seed"] == 11))]
    check(len(tasks) == (6 if probe else 600), "missing IK cases")
    bot = open_solver()
    cases = {}
    start = time.monotonic()
    with get_context("fork").Pool(workers) as pool:
        for name, cid, data in pool.imap_unordered(evaluate_one, tasks, chunksize=2):
            check(name == role and cid not in cases, "IK pairing")
            cases[cid] = data
            if len(cases) % 60 == 0:
                print(role, len(cases), round(time.monotonic()-start, 1), flush=True)
    cases = dict(sorted(cases.items()))
    stats = {k: summary([v for v in cases.values() if k == "all" or v["kind"] == k], bot.names)
             for k in ("all", "express", "hold", "rise")}
    check(probe or stats["all"]["frames"] == 81000, "missing IK frames")
    write(out, dict(variant=role, probe=probe, source=sha256(folder/"serialized.json"), solver=LOCK,
          audit=code_id("pink_audit"), hz=FPS, history=H, output_hz=90, axes=bot.names,
          velocity_limit_rad_s=bot.caps.tolist(), stats=stats, cases=cases,
          elapsed_s=time.monotonic()-start))
    print("IK_DONE", role, len(cases), stats["all"]["hand_mm"], stats["rise"]["out"]["rate_clips"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", choices=(0,*SEEDS), type=int, required=True)
    p.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    run(args.seed, args.workers, args.probe)
