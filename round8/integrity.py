"""Seal or re-verify the private run, including both sets of actual NPY/mesh captures."""
import argparse
from pathlib import Path

from round1.codec import check,sha256
from round3.protocol import load_json
from round4.baselines import datasets
from round7.compare import multi
from .compare import ROLES,verify_inputs,locked_output
from .contrast import raw_pairs
from .crossed import get_data
from .data import root
from .performance import inspect
from .side_pairs import material,read
from .surface import groups,folder


def inherited(tag_dir, rows, data, mesh):
    """Check whether deep hand frames started from penetrating history, same display rig."""
    import numpy as np
    from round1.codec import read_npz,decode201,forward_kinematics,PARENTS
    from .fingers import geometry
    hand=geometry()[0]

    def measure(x,rig):
        c=decode201(x,rig)
        j,q=forward_kinematics(c["pose_mats"],rig,PARENTS,c["transl"])
        return ((q[:,20:22,1:2]@hand)[:,:,0].min(-1)+j[:,20:22,1]).min(-1)

    inputs={}
    penetrated=[]
    for r in rows:
        k=r["case_id"]
        path=tag_dir/"motions"/(k+".npz")
        check(sha256(path)==data["sha256"][k],"wrong display history")
        z=read_npz(path)
        pid=r["prefix_id"]
        if pid not in inputs:
            inputs[pid]=(z["past"],float(measure(z["past"][-2:],z["rest"])[-1]))
        history,minimum=inputs[pid]
        check(np.array_equal(history,z["past"]),"display history changed across cases")
        if mesh["cases"][k]["hands5"]:
            penetrated.append(minimum)
    check(len(inputs)==40 and len(penetrated)==mesh["stats"]["all"]["hands5_clips"],
          "wrong primary subset")
    return dict(prefixes=sum(m<-.05 for _,m in inputs.values()),clips=len(penetrated),
                inherited=sum(m<-.05 for m in penetrated))


def audit():
    here=root()
    home=Path(__file__).resolve().parents[1]
    files=[home/"tests/test_round8.py",home/"round8/replay.sh",home/"round8/review.html"]
    files+=list((home/"round8").glob("*.py"))
    files+=[here/k for k in ("pilot_summary.json","paired_dev.json","delta/manifest.json",
        "calibration.json","calibration.npz","agreement.json","exposure.json","local_priors.json","receptive.json",
        "window_prior.json","crop_audit.json","wave_audit.json","gaps.json","crossings.json","variance.json","stability/design.json","stability/summary.json",
        "crossed/design.json","crossed/centered/summary.json","crossed/paired.json",
        "http_raw_misses.json","centered_raw_misses.json","http/http_misses.json",
        "centered/http_misses.json",
        "centered/contrast.json","Round8_Offline.html","Original_Offline.html")]
    for name in ("review","original_review"):
        files.extend(here/name/k for k in ("index.html","plan.json","manifest.json","projections.json"))
    from .handview import package as verify_hands, targets
    verify_hands(False)
    files.extend([here/"Hands_Offline.html",home/"round8/handview.html"])
    files.extend(here/"hand_detail"/f"{i:02d}.json" for i,_ in targets())
    from .timing import ORDER,summary as latency
    latency()
    files.append(here/"timing_repeat/summary.json")
    for role in ORDER:
        files.extend(here/"timing_repeat"/role/n for n in ("repeat.json","startup.json","timing.jsonl"))
    from .restart import inspect as restart_check
    restart_check()
    files.append(here/"restart/summary.json")
    for role in ROLES[-2:]:
        d=here/"restart"/role
        files.extend(d/k for k in ("identity.json","startup.json","timing.jsonl","run.json"))
        files.extend(d/tag/"serialized.json" for tag in ("primary","swap","turns","novel"))
    window=load_json(here/"window_prior.json")
    check(window["source"]==sha256(home/"round8/window_prior.py") and
          window["quality"]==sha256(home/"round8/quality.py") and
          window["control"]==sha256(here/"crop_audit.json"),"window prior changed")
    crop=load_json(here/"crop_audit.json")
    check(crop["source"]==sha256(home/"round8/crop_audit.py") and
          crop["scores"]==sha256(here/"agreement.json"),"window audit changed")
    dev=load_json(here/"paired_dev.json")
    check(dev["pass_gate"],"additional sampler rejected")
    rows,past=datasets()
    tests=groups()
    extra,_=get_data()
    material()
    from .stability import summary as check_noise
    check_noise()
    from . import gaps,crossings
    gaps.material()
    crossings.material()
    from .wave_audit import material as wave_report
    wave_report()
    print("EXTRA",len(extra)*8,"lateral and",256*8,"multi-request segments")
    for trial in ("http","centered"):
        base=here/trial
        files.extend(base/n for n in ("comparison.json","audit.json","limits.json","diagnostics.json"))
        table=load_json(base/"comparison.json")
        check(load_json(base/"audit.json")["comparison"]==sha256(base/"comparison.json")
              and load_json(base/"limits.json")["source"]==sha256(base/"audit.json")
              and load_json(base/"diagnostics.json")["comparison"]==sha256(base/"comparison.json"),
              "stale tables")
        tested=0
        for role in ROLES:
            is8=role.startswith("r8_")
            if not is8 and trial=="centered":
                continue
            raw,timing=locked_output(role,trial)
            check(raw["primary"]["bitwise"]==160 and
                  timing["plan"]==table["variants"][role]["plan"], "bypass or plan drift")
            if is8:
                inspect(trial,role)
                seed=role.split("_")[1]
                path=here/seed/("raw" if trial=="http" else trial)
                files.extend(path/n for n in ("raw.json","offline.json","primary/complete.json",
                                               "swap/complete.json"))
                files.extend(base/role/n for n in ("summary.json","startup.json","timing.jsonl",
                          "identity.json","plan.json","novel/salute_diagnostic.json"))
                files.extend(here/"episode"/seed/n for n in ("verified.json","flow.npz"))
                if trial=="centered":
                    raw_pairs(seed,rows)
            for tag,seq in tests.items():
                data,mesh=verify_inputs(role,tag,trial,seq,past)
                check(mesh["stats"]["all"]["frames"]==sum(r["future_frames"] for r in seq),
                      "unpaired frame count")
                if tag=="primary" and is8:
                    print("HAND_ENTRY",trial,role,inherited(folder(role,tag,trial),seq,data,mesh))
                if tag=="turns":
                    chains=multi(seq,data["scores"]["normalized"],data["mesh"])
                    check(chains==table["variants"][role]["groups"][tag]["multi"],"chain drift")
                d=folder(role,tag,trial)
                if is8:
                    files.extend([d/"serialized.json",base/role/"surface"/(tag+".json")])
                for r in seq:
                    k=r["case_id"]
                    check(data["sha256"][k]==sha256(d/"motions"/(k+".npz")),"response has changed")
                tested+=len(seq)
        print("HTTP",trial,tested,"archived motions",flush=True)
        for role in (ROLES if trial=="centered" else ROLES[-2:]):
            read(trial,role,extra)
            files.extend(here/"stability"/trial/role/n for n in ("results.json","startup.json"))
            files.extend(here/"crossed"/trial/role/n for n in ("results.json","startup.json"))
    check(len(extra)==256,"additional coverage")
    return "".join(sha256(p)+"  "+str(p)+"\n" for p in sorted(set(files)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--record",action="store_true")
    a=parser.parse_args()
    text=audit()
    digest=root()/"release.sha256"
    if a.record:
        with digest.open("x") as f:
            f.write(text)
    check(digest.read_text()==text,"evidence drift")
    print("INTEGRITY_OK",len(text.splitlines()),sha256(digest))
