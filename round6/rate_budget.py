"""Offline feasibility of fixed-duration joint tracking. No control outputs.

For each joint, compare the original 30 Hz knots against the tightest
uniform-error band containing a speed-bounded curve with the same start.
Only retain error summaries, never projected angles or robot commands.
"""
import argparse
from contextlib import redirect_stdout
import io
from multiprocessing import get_context

import numpy as np

from round1.codec import check, decode201, sha256
from round3.protocol import load_json, write
from round4.baselines import datasets
from round5.clean import project
from round5.rig import rebase
from .config import SEEDS, code_id, output
from .pink_audit import FPS, H, LOCK, limits, open_solver

PAST = {}


def bound(q, caps, hz):
    """Return an L-infinity fit, its tight error bound and path time floor.

    The last observed frame is fixed. Between any two later samples the
    excess travel over the speed budget has to be paid by the two errors.
    From the fixed start the full excess must be paid by one error.
    Midpoint of the lower/upper cones attains the first bound. Intersecting
    with the reachable interval from q[0] attains both bounds. This uses
    future samples, assumes linear interpolation and ignores acceleration.
    """
    q = np.asarray(q, dtype=np.float64)
    caps = np.asarray(caps, dtype=np.float64)
    check(q.ndim == 2 and len(q) > 1 and caps.shape == (q.shape[1],) and
          np.isfinite(q).all() and np.isfinite(caps).all() and np.all(caps > 0)
          and np.isfinite(hz) and hz > 0, "bad joint trace")
    t = np.arange(len(q))[:, None] * (caps / hz)

    def majorant(x):
        left = np.maximum.accumulate(x+t, axis=0)-t
        right = np.maximum.accumulate((x-t)[::-1], axis=0)[::-1]+t
        return np.maximum(left, right)

    high = majorant(q)
    midpoint = (high-majorant(-q)) * .5
    fit = np.clip(midpoint, q[0]-t, q[0]+t)
    cost = max(float((high-q).max())*.5, float((np.abs(q-q[0])-t).max()))
    check(np.array_equal(fit[0], q[0]) and
          abs(float(np.abs(fit-q).max())-cost) < 1.e-8 and
          np.all(np.abs(np.diff(fit, axis=0))*hz <= caps+1.e-8), "infeasible fit")
    # Optimistic time if all knots must be visited in order, speed only.
    duration = (np.abs(np.diff(q, axis=0))/caps).max(axis=1).sum()
    return fit, cost, float(duration)


def measure(task):
    row, path, ref = task
    check(sha256(path) == ref["input_sha256"], "wrong response")
    past = PAST[row["prefix_id"]]
    with np.load(path, allow_pickle=False) as pack:
        head, _ = rebase(past["hy"], past["rest_joints"], pack["rest"])
        data = decode201(np.concatenate((head, pack["native"])), pack["rest"])
    q = data["pose_mats"]
    with redirect_stdout(io.StringIO()):
        bot = open_solver()
        ans = bot.process_motion(data["joints"], q[:, 12] @ q[:, 15],
                                 fps=FPS, timestamps=np.arange(len(q))/FPS)
    out = ans["dof"]
    prev = limits(out, 90, bot)
    check(prev["outside"] == ref["out"]["outside"] and prev["speed"] == ref["out"]["speed"]
          and abs(prev["peak"]-ref["out"]["peak"]) < 1.e-5, "solver replay drift")
    knots = out[::3]
    x = knots[H-1:]
    y, delta, floor = bound(x, bot.caps, FPS)
    n = row["future_frames"]
    check(len(y) == n+1 and np.max(bot.limits[:, 0]-x) < 1.e-5 and
          np.max(x-bot.limits[:, 1]) < 1.e-5, "invalid input angles")
    # Verify the full output time grid explicitly, including the seam.
    fitted = np.concatenate((knots[:H-1], y))
    sampled = fitted[:-1,None,:]+np.diff(fitted,axis=0)[:,None,:]*(np.arange(3)[None,:,None]/3)
    actual = limits(np.concatenate((sampled.reshape(-1, 28), fitted[-1:])), 90, bot)
    check(actual["steps"] == 3*n and not actual["outside"] and not actual["speed"], "limit error")
    targets = np.array(bot.requested)[H:]
    err = np.linalg.norm(bot.fk_for_output(y[1:])-targets, axis=-1)*1000.
    return row["case_id"], dict(kind=row["condition"], seconds=n/FPS, min_time=floor,
        min_deg=float(np.rad2deg(delta)), hand=float(err[:, :2].mean()), ankle=float(err[:, 2:].mean()),
        previous_hand=ref["hand_mm"], previous_ankle=ref["ankle_mm"], peak_ratio=actual["maximum"],
        speed=actual["speed"], outside=actual["outside"])

def run(seed, probe):
    global PAST
    role = "r6_"+str(seed) if seed else "r5_4k"
    root = output()
    source = root/"ik"/(role+".json")
    report = load_json(source)
    base = root/str(seed)/"http" if seed else project()
    folder = base/"anchored"/role
    check(not report["probe"] and report["solver"] == LOCK and
          report["source"] == sha256(folder/"serialized.json"), "missing IK comparison")
    sets, PAST = datasets()
    tasks = [(r, folder/"motions"/(r["case_id"]+".npz"), report["cases"][r["case_id"]])
             for r in sets["primary"] if r["prefix_id"] and
             (not probe or (r["prefix_id"] in ("P01", "P02") and r["seed"] == 11))]
    cases = {}
    with get_context("fork").Pool(4) as pool:
        for key, val in pool.imap_unordered(measure, tasks, chunksize=2):
            cases[key] = val
            if len(cases) % 100 == 0:
                print(role, len(cases), flush=True)
    check(len(cases) == (6 if probe else 600), "incomplete coverage")
    stats = {}
    for kind in ("all", "rise", "express", "hold"):
        for sec in (0, 3, 6):
            values = [v for v in cases.values() if (kind == "all" or v["kind"] == kind) and
                      (not sec or v["seconds"] == sec)]
            if not values:
                continue
            key = kind + str(sec or "")
            stats[key] = dict(n=len(values), long=sum(v["min_time"] > v["seconds"]+1.e-6 for v in values),
                over5=sum(v["min_deg"] > 5. for v in values), **{
                    k: np.percentile([v[k] for v in values], [50, 95, 100]).tolist()
                    for k in ("min_time", "min_deg", "hand", "ankle", "previous_hand", "previous_ankle")})
            if not sec:
                print(role, key, stats[key], flush=True)
    if not probe:
        path = root/"ik"/(role+"_budget.json")
        check(not path.exists(), "keep previous analysis")
        write(path, dict(reference=sha256(source), code=code_id("rate_budget", "pink_audit"),
                         cases=dict(sorted(cases.items())), stats=stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(0,*SEEDS), required=True)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    run(args.seed, args.probe)
