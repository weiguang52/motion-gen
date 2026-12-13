"""Identify angle overshoot during 30 to 90 Hz conversion. Offline counts only."""
import argparse
from contextlib import redirect_stdout
import io
from multiprocessing import get_context

import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d

from round1.codec import decode201, sha256, check
from round3.protocol import load_json, write
from round4.baselines import datasets
from round5.rig import rebase
from .config import SEEDS, output, code_id
from .pink_audit import open_solver, limits, FPS, LOCK

HISTORY = {}


def measure(task):
    r, path, ref = task
    h = HISTORY[r["prefix_id"]]
    key = r["case_id"]
    check(sha256(path)==ref["input_sha256"], "mismatched source")
    with np.load(path,allow_pickle=False) as f:
        x,_ = rebase(h["hy"],h["rest_joints"],f["rest"])
        data = decode201(np.concatenate([x,f["native"]]),f["rest"])
    q = data["pose_mats"]
    clock = np.arange(len(q))/FPS
    with redirect_stdout(io.StringIO()):
        bot = open_solver()
        result = bot.process_motion(data["joints"],q[:,12] @ q[:,15],fps=FPS,timestamps=clock)
    ticks = np.minimum(result["timestamps"],clock[-1])
    angles = result["dof"]
    knots = angles[::3]
    check(angles.shape == (3*(len(clock)-1)+1,28) and np.allclose(clock,ticks[::3],rtol=0,atol=1.e-10),
          "bad timestamp")
    curves = dict(cubic=angles, linear=interp1d(clock,knots,axis=0)(ticks),
                  pchip=PchipInterpolator(clock,knots,axis=0)(ticks))
    v = {"knots":limits(knots,FPS,bot)}
    for name,curve in curves.items():
        check(np.allclose(curve[::3],knots,rtol=0,atol=1.e-8) and np.isfinite(curve).all(),"bad knots")
        v[name] = limits(curve,90,bot)
    check(v["cubic"]["outside"]==ref["out"]["outside"] and v["cubic"]["speed"]==ref["out"]["speed"]
          and abs(v["cubic"]["peak"]-ref["out"]["peak"])<.00001, "failed to replay original solver")
    return key,{k:{j:data[j] for j in ("speed","outside","worst_deg","peak","steps")} for k,data in v.items()}


def run(seed):
    global HISTORY
    sets,HISTORY = datasets()
    role = "r6_"+str(seed)
    base = output()/"ik"
    original = base/(role+".json")
    ref = load_json(original)
    check(not ref["probe"] and ref["solver"]==LOCK, "requires full solver evidence")
    folder = output()/str(seed)/"http/anchored"/role/"motions"
    tasks = [(r,folder/(r["case_id"]+".npz"),ref["cases"][r["case_id"]])
             for r in sets["primary"] if r["prefix_id"]]
    data = {}
    with get_context("fork").Pool(5) as pool:
        for k,v in pool.imap_unordered(measure,tasks,chunksize=2):
            data[k]=v
            if len(data)%100==0:
                print(role,len(data),flush=True)
    check(len(data)==600,"incomplete ablation")
    summary = {}
    for tag in ("all","rise","hold","express"):
        summary[tag]={}
        for mode in ("knots","cubic","linear","pchip"):
            g = [v[mode] for k,v in data.items() if tag=="all" or ref["cases"][k]["kind"]==tag]
            summary[tag][mode]=dict(angle=sum(x["outside"]>0 for x in g),rate=sum(x["speed"]>0 for x in g),
                  peak95=float(np.percentile([x["peak"] for x in g],95)),max_deg=max(x["worst_deg"] for x in g),
                  steps=sum(x["speed"] for x in g),n=sum(x["steps"] for x in g))
    write(base/(role+"_interpolation.json"),dict(reference=sha256(original),summary=summary,
          source=code_id("resample","pink_audit"),cases=data))
    print("INTERPOLATION",role,summary["all"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",choices=SEEDS,type=int,required=True)
    run(p.parse_args().seed)
