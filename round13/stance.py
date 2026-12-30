"""Reconstruct balance and across-turn drift from the actual exported poses."""
import argparse
import numpy as np

from round1.codec import check, sha256, read_npz
from round3.protocol import load_json
from round12.audit import verified, motion
from round12.plan import load
from round12.histories import read, rigs
from round5.rig import rebase
from .attitude import measure, describe, summary, LABELS
from .paths import SEEDS, code, root, record, folder
from .probe import selection, OPTIONS


def brief(title, rows):
    s = summary(rows)
    print(title, len(rows), "abs.bias 50/95", np.round(
        np.array(s["bias"]["absolute"])[[0, 2], :9], 2).tolist(), flush=True)
    return s


def delta(rows, baseline):
    check(len(rows) == len(baseline) and len(rows) > 0, "unpaired drift")
    a, b = map(np.asarray, (rows, baseline))
    return dict(change_abs=np.mean(abs(a)-abs(b), axis=0).tolist(),
                signed_change=np.mean(a-b, axis=0).tolist(),
                residual=np.percentile(abs(a-b), [50, 95, 100], axis=0).tolist(),
                corr=[float(np.corrcoef(p, q)[0, 1]) if min(np.std(p), np.std(q))>1.e-6 else None
                      for p, q in zip(a.T, b.T)])


def summarise(lookup):
    _, raw = read()
    study, display = rigs()
    base = {k: describe(measure(rebase(h, study, display)[0], display)) for k, h in raw.items()}
    data = dict(columns=LABELS, origins=base, rows={})
    info = {}
    for r in load()["rows"]:
        if r["phase"] not in ("single", "multi"):
            continue
        z = lookup(r["case_id"])
        check(np.array_equal(z["rest"], display), "display rig drift")
        a = measure(np.concatenate([z["past"][-1:], z["native"]]), display)
        current = describe(a[1:])
        data["rows"][r["case_id"]] = dict(prefix=r["prefix"], previous=a[0].tolist(), **current)
        info[r["case_id"]] = r
    groups = {}
    for name, phase, turn in (("single", "single", 1), ("multi", "multi", 0),
                              ("first", "multi", 1), ("second", "multi", 2), ("last", "multi", 3)):
        ids = [k for k, r in info.items() if r["phase"] == phase and (not turn or r["turn"]==turn)]
        rows = [data["rows"][k] for k in ids]
        check(len(rows) == (704 if phase=="single" else 384 if not turn else 128), "partial stage")
        d = brief(name, rows)
        before = [base[r["prefix"]]["end"] for r in rows]
        first = [data["rows"][info[k]["chain"]+"-1"]["tail"] for k in ids]
        d.update(n=len(rows),
                 origin=delta([r["tail"] for r in rows], before),
                 step=delta([r["tail"] for r in rows], [r["previous"] for r in rows]),
                 chain=delta([r["tail"] for r in rows], first))
        if name=="last":
            print("TURN3_MINUS1", np.round(d["chain"]["change_abs"][:7], 3).tolist())
        groups[name] = d
    data.update(groups=groups, input_stats=summary(list(base.values())))
    return data


def run(role, verify):
    if role.startswith("r13_"):
        dest = folder(role)
        archive = load_json(dest/"responses.json")
        check(sha256(dest/"responses.json") == load_json(dest/"complete.json")["responses"], "missing capture")
    else:
        dest, archive = verified(role)
    stats = summarise(lambda cid: motion(dest, cid, archive["rows"][cid]))
    record(root()/f"balance_{role}.json", dict(**stats, source=sha256(dest/"responses.json"),
           code=code("attitude", "stance")), verify)


def ablate(seed, verify):
    role = "r11_"+str(seed)
    dest, archive = verified(role)
    p = root()/"probe"/role
    d = load_json(p/"complete.json")
    check(d["identity"] == archive["identity"] and d["baseline"] == sha256(dest/"responses.json")
          and d["code"] == code("probe", "probe_entry", "probe_worker"), "invalid study")
    result = {k:{} for k in OPTIONS}
    for r in selection():
        key = r["case_id"]
        src = p/(key+".npz")
        orig = archive["rows"][key]
        z = motion(dest, key, orig)
        rec = d["rows"][key]
        check(rec["sha"] == sha256(src) and rec["input"] == orig["input"], "unpaired")
        rows = read_npz(src)
        for arm in OPTIONS:
            x = rows[arm]
            if arm == "original":
                check(np.abs(x-z["native"]).max() == rec["delta"], "different control")
            a = measure(np.concatenate((z["past"][-1:], x)), z["rest"])
            result[arm][key] = dict(prev=a[0].tolist(), **describe(a[1:]))
    groups = {}
    for arm, cell in result.items():
        stats = {}
        for phase in ("all", "single", "multi"):
            ids = [r["case_id"] for r in selection() if phase in ("all", r["phase"])]
            z = [cell[k] for k in ids]
            s = brief(arm, z) if phase=="all" else summary(z)
            s.update(n=len(z), paired=delta([r["tail"] for r in z],
                     [result["original"][k]["tail"] for k in ids]),
                     origin=delta([r["tail"] for r in z], [r["prev"] for r in z]))
            stats[phase] = s
        groups[arm] = stats
    record(root()/f"probe_{role}.json", dict(rows=result, groups=groups, source=sha256(p/"complete.json"),
           code=code("attitude", "stance")), verify)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family", choices=("r6", "r11", "r13", "probe"))
    p.add_argument("--seed", choices=SEEDS, type=int)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    for seed in ([args.seed] if args.seed else SEEDS):
        if args.family=="probe":
            ablate(seed, args.verify)
        else:
            run(args.family+"_"+str(seed), args.verify)
