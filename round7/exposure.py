"""Coverage and full-interval clap statistics. No phase landmarks or strength filter."""
from collections import Counter
import os
from pathlib import Path

import numpy as np

from round1.codec import check, decode201, sha256, read_npz
from round3.protocol import PACK, load_json, write
from round4.baselines import datasets
from round4.prepare import PARENT
from .protocol import cadence


def describe(rows):
    result = dict(n=len(rows), repeat=sum(c["closures"] >= 2 for c in rows),
                  once=sum(c["closures"] == 1 for c in rows), missed=sum(not c["closures"] for c in rows))
    for field in ("excursion_cm", "intervals_s"):
        v = [np.median(c[field]) for c in rows if c[field]]
        result[field] = np.round(np.percentile(v, [10,50,90]), 3).tolist() if v else None
    return result


def main():
    t = Path(os.environ["T"])
    z = Path(os.environ["Z"])
    held = set(load_json(PACK/"round3.json")["held"])
    check(sha256(PACK/"round3.json") == PARENT and len(held) == 16, "pack")
    data = load_json(PACK/"round3.json")["records"]
    local = [x for x in data if x["pool"] == "local"]
    check(all(not {x["group"], x["actor"]} & held for x in data), "overlap")
    used = load_json(z/"phases.json")["items"]
    chosen = {r["donor"] for r in used.values() if r["use"]}
    labels = [r for r in data if r["pool"] == "implicit"]
    rig = np.load(PACK/"rest.npy", allow_pickle=False)
    def observe(x):
        c = decode201(x, rig)
        return cadence(c["joints"], c["pose_mats"])
    claps = {}
    for row in local:
        if row.get("action") != "clap":
            continue
        path = PACK/"features"/(row["id"]+".npz")
        check(sha256(path) == row["sha256"], "local digest")
        x = read_npz(path)["hy"]
        check(set(row["parts"]) == {"left_arm","right_arm"}, "invalid clap")
        # The approved arm channels alone suffice in a common chest frame.
        clip = np.zeros_like(x)
        clip[:, 3:135] = np.tile([1.,0.,0.,1.,0.,0.], 22)
        clip[:, 81:93] = x[:, 81:93]
        clip[:, 99:135] = x[:, 99:135]
        claps[row["id"]] = observe(clip)
    n = dict(local=len(local), assigned=sum(bool(x.get("action")) for x in local),
             by_label=dict(Counter(str(x.get("action")) for x in local)),
             paired=len(labels), donors=len({x["parents"][1] for x in labels}),
             phase_ids=len(used), selected=sum(r["use"] for r in used.values()), selected_donors=len(chosen),
             claps_selected=len(chosen & claps.keys()), local_claps=describe(list(claps.values())),
             selected_claps=describe([v for k,v in claps.items() if k in chosen]))
    results = {}
    by_id = {r["case_id"]:r for r in datasets()[0]["primary"]}
    for p in (t/"attribution").glob("*.json"):
        raw = load_json(p)
        stats = []
        for name, digest in raw["files"].items():
            source = p.parent/name
            check(sha256(source) == digest, "probe changed")
            d = read_npz(source)
            for cid,x in zip(d["ids"],d["motion"]):
                if by_id[cid]["action"] == "clap":
                    stats.append(observe(x))
        check(len(stats) == 20, "clap count")
        results[p.stem] = describe(stats)
    print(n)
    print(results)
    if len(results) == 10:
        write(t/"exposure.json", dict(corpus=n, donors=claps, probe=results))


if __name__ == "__main__":
    main()
