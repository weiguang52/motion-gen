"""Re-score every R7 raw response, especially the no-history bypass, against the archived base."""
import argparse
from collections import Counter

import numpy as np

from round1.codec import check, read_npz, sha256
from round3.protocol import bins, load_json, write, ROOT
from round4.baselines import PROTOCOL, datasets
from round4.evidence import score
from round6.evaluate import cohort
from .data import root
from .learn import weights
from .sample import recipe


def replay(seed, trial):
    sets, past = datasets()
    dest = root()/str(seed)/trial
    out = {}
    summary = {}
    _, meta = weights(seed,"cpu")
    ref = ROOT/"predictions/hy"
    base = load_json(ref/"complete.json")
    check(base["manifest"]==PROTOCOL and base["batch"]==10, "wrong controls")
    for tag in ("primary","swap"):
        path = dest/tag
        config = load_json(path/"complete.json")
        check(config["source"]==recipe() and config["adapter"]==meta["sha256"] and
              config["model_calls"]==16 and config["manifest"]==PROTOCOL and config["batch"]==10
              and config["checkpoint"]==base["checkpoint"] and config["seed"]==seed and
              config["evidence"]==sha256(root()/"calibration.npz"), "wrong group")
        stats = {}
        wrist,actions = Counter(),Counter()
        for i,(h,n,rows) in enumerate(bins(sets[tag],10)):
            file = path/f"pack_{i:03}.npz"
            check(sha256(file)==config["files"][file.name],"corrupt motion")
            data = read_npz(file)
            check(data["ids"].tolist()==[r["case_id"] for r in rows] and
                  data["result"].shape==(len(rows),n+h,201), "wrong response order")
            if not h:
                check(tag=="primary" and sha256(ref/file.name)==base["files"][file.name],"stock motion")
                original = read_npz(ref/file.name)
                check(np.array_equal(data["ids"],original["ids"]),"unpaired control")
            for j,(r,x) in enumerate(zip(rows,data["result"])):
                p = past[r["prefix_id"] or "P01"]
                check(not h or np.array_equal(x[:20],p["hy"]),"prefix mutation")
                d = score(x,r,p["rest_joints"])
                if not h:
                    d["equal"] = np.array_equal(x,original["base"][j])
                    d["max_delta"] = float(np.abs(x-original["base"][j]).max())
                else:
                    from round6.evaluate import diagnose
                    d.update(diagnose(x,r,p["rest_joints"]))
                    wrist[r["condition"]] += int(d["wrist_min_cm"] < -5)
                    if r["condition"]=="express":
                        actions[r["action"]]+=int(d["continuous_success"])
                stats[r["case_id"]]=d
        check(len(stats)==len(sets[tag]),"raw sample count")
        out[tag]=stats
        summary[tag]=dict(**cohort(sets[tag],stats),wrist=dict(wrist),actions=dict(actions),
                          archive=sha256(path/"complete.json"))
        print("RAW",seed,tag,summary[tag])
    write(dest/"raw.json",out)
    write(dest/"offline.json",dict(**summary,raw=sha256(dest/"raw.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",required=True,type=int)
    p.add_argument("--trial",default="raw")
    args=p.parse_args()
    replay(args.seed,args.trial)
