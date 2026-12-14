"""Independent checks of delivered trajectories, including paired development-independent noise."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from round1.codec import check, sha256, read_npz
from round3.protocol import load_json, write
from round5.clean import digest
from .data import root
from .bridge import roster
from .measures import ROLES, archive, source
from .surface import folder
from .metrics import measure, stats


def table(tag, cases, role):
    doc = archive(role, tag)
    out = {}
    for r in cases:
        k, act = r["case_id"], r["action"]
        if not act.startswith(("wave_", "point_")):
            continue
        f = folder(role, tag)/"motions"/(k+".npz")
        check(sha256(f) == doc["sha256"][k], "changed archive")
        z = read_npz(f)
        check(len(z["native"]) == r["future_frames"], "future length")
        # Display thorax coordinates. No history, leg or whole-body shift.
        obs = measure(z["native"][:, 75:135], z["rest"], act)
        passed = [bool(doc["scores"][q][k]["continuous_success"]) for q in ("normalized", "native")]
        out[k] = dict(**obs, task=act, length=r["future_frames"], seed=r["seed"], prefix=r["prefix_id"], group=r.get("group", r["prefix_id"]),
                      score=passed[0], display=passed[1], joint=passed[1] and obs.get("single", obs.get("full")))
    groups = {}
    for task in ("wave", "point"):
        group = [v for v in out.values() if v["task"].startswith(task)]
        if group:
            groups[task] = dict(stats(group)[task], **{k: sum(r[k] for r in group)
                                  for k in ("score", "display", "joint")})
            for n in sorted({r["length"] for r in group}):
                part = [r for r in group if r["length"] == n]
                groups[task+"_"+str(n)] = stats(part)[task]
    if tag in ("primary", "swap", "crossed", "stability"):
        n = {"primary": 40, "swap": 40, "crossed": 128, "stability": 128}[tag]
        check(groups["wave"]["n"] == n and (tag == "stability" or groups["point"]["n"] == n),
              "incorrect per-action denominator")
    return dict(data=sha256(source(role, tag)), cases=out, groups=groups)


def paired(before, after, unit, field, task):
    clusters = defaultdict(list)
    keys = list(before)
    check(set(keys) == set(after), "unpaired replays")
    for k in keys:
        a, b = before[k], after[k]
        if not a["task"].startswith(task):
            continue
        check(all(a[f] == b[f] for f in ("task", "length", "seed", "prefix", "group")), "case drift")
        clusters[a[unit]].append(int(b[field])-int(a[field]))
    check(len(clusters) >= 2, "no clusters")
    values = np.array([[sum(c), len(c)] for c in clusters.values()])
    pick = np.random.default_rng(121310).integers(0, len(values), (10000, len(values)))
    c = values[pick].sum(1)
    differences = np.concatenate(list(clusters.values()))
    return dict(unit=unit, clusters=len(values), delta_pp=round(float(differences.mean())*100., 3),
                interval_pp=np.round(np.percentile(100.*c[:, 0]/c[:, 1], [2.5, 97.5]), 3).tolist(),
                gains=int(sum(differences > 0)), losses=int(sum(differences < 0)))


def run(roles):
    dest = root()/"observed"
    dest.mkdir(exist_ok=True)
    cases = roster()
    for role in roles:
        result = {k: table(k, cases[k], role) for k in ("crossed", "swap", "primary", "stability", "turns")}
        row = result["crossed"]["groups"]
        write(dest/(role+".json"), dict(items=result, code=sha256(Path(__file__)),
              metric=sha256(Path(__file__).with_name("metrics.py")), roster=digest(cases)))
        print("DIAG", role, row["wave"], row["point"], flush=True)


def finish():
    cases = roster()
    records = {}
    for role in ROLES:
        d = load_json(root()/"observed"/(role+".json"))
        check(d["roster"] == digest(cases) and d["code"] == sha256(Path(__file__)) and
              d["metric"] == sha256(Path(__file__).with_name("metrics.py")), "scoring version")
        for tag, item in d["items"].items():
            check(item["data"] == sha256(source(role, tag)), "input changed")
        records[role] = d["items"]
    deltas = {}
    for role in ROLES[-2:]:
        deltas[role] = {}
        for v in (6, 8, 9):
            other = "r"+str(v)+"_"+role.split("_")[1]
            rows = {}
            for tag in ("crossed", "swap", "stability"):
                part = {}
                for what, fields in (("wave", ("score", "full", "joint")),
                                     ("point", ("score", "single", "repeated", "joint"))):
                    if tag == "stability" and what == "point":
                        continue
                    a, b = [records[k][tag]["cases"] for k in (other, role)]
                    unit = "seed" if tag == "stability" else "group"
                    part[what] = {f: paired(a, b, unit, f, what) for f in fields}
                rows[tag] = part
            deltas[role][other] = rows
    write(root()/"observations.json", dict(by_role={v: {k: d["groups"] for k, d in tags.items()}
          for v, tags in records.items()}, paired=deltas, source=sha256(Path(__file__))))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("roles", nargs="*")
    args = p.parse_args()
    check(set(args.roles) <= set(ROLES), "bad variant")
    run(args.roles) if args.roles else finish()
