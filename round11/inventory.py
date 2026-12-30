"""Audit fine-tuning language and existing probes before proposing novel intention families.

The gate is conservative: include early, superseded training manifests too. This
does not certify the contents of HY's pretraining set or unannotated movements.
"""
from pathlib import Path
import re

from round1.codec import check, sha256
from round3.protocol import PACK, load_json
from round3.compose import VERBS
from round5.clean import digest
from round9.bridge import roster
from round10.sources import ninth, eighth, root as tenth
from round7.data import root as seventh


def index():
    # R4 windows index R3 rows; R5 filters them. R6 reuses the support and
    # contact routes. Include the R8 development prompts and all old test tasks.
    o = tenth().parent
    groups = {}
    identity = {}

    def add(tag, file, read):
        v = list(read(load_json(file)))
        check(all(isinstance(a, str) and a.strip() for a in v) and v, "missing language")
        groups[tag] = v
        identity[tag] = sha256(file)

    for stage, sub in (("r1a", "round1_issue10_20261212/pack1/manifest.json"),
                       ("r1b", "round1_issue10_20261212/pack2/manifest.json"),
                       ("r2a", "round2_issue10_20261212/pack/manifest.json"),
                       ("r2b", "round2_issue10_20261212/pack/round2.json"),
                       ("r3a", "round3_issue10_20261212/pack/round3.json"),
                       ("r3", PACK/"round3.json")):
        add(stage, o/sub, lambda d: (r["text"] for r in d["records"]))
    r4 = o/"round4_issue10_20261212/data/round4.json"
    check(load_json(r4)["parent"] == identity["r3"], "different R4 source")
    identity["r4"] = sha256(r4)
    from round6.rollout import UP
    groups["r6"] = list(UP)
    groups["lexicon"] = [v for values in VERBS.values() for v in values]
    add("r7", seventh()/"teacher/manifest.json",
        lambda d: list(d["captions"])+[r["prompt"] for r in d["rows"]])
    add("r7real", seventh()/"supplement/manifest.json",
        lambda d: (t for r in d["rows"] for t in VERBS[r["action"]]))
    add("r8", eighth()/"delta/manifest.json", lambda d: (t for r in d["rows"] for t in r["text"]))
    for k, f in (("r9", ninth()/"short/manifest.json"), ("r10", tenth()/"bank.json")):
        add(k, f, lambda d: (t for r in d["rows"] for t in r["forms"]))
    from round4.baselines import datasets
    from round8.pilot import ACTIONS
    groups["old_test"] = list(ACTIONS.values())+[r["prompt"] for r in datasets()[0]["primary"]]+[r["prompt"] for rows in roster().values() for r in rows]
    return groups, identity


def canonical(t):
    return " ".join(re.findall(r"[a-z]+", t.casefold()))


def snapshot(groups, identity):
    result = sorted({canonical(t) for rows in groups.values() for t in rows})
    return result, dict(hashes=identity, counts={k: len(v) for k, v in groups.items()},
                        vocabulary=digest(result), size=len(result))
