"""Preserve the exact R13 worker. Nothing in round14 runs inside its process."""
import argparse

import numpy as np

from round1.codec import check, read_npz, sha256
from round3.protocol import load_json, write
from round5.clean import digest
from round9.bridge import fingerprint
from round13.client import capture, runtime, session
from round13.paths import ROLES
from .freeze import BASE, LOCK, CHOSEN, design, root, select


def freeze():
    p = root()
    count, qualified = select()
    origins, records = {}, {}
    for i, key in enumerate(CHOSEN):
        origins[f"N{i+1:02d}"], records[f"N{i+1:02d}"] = qualified[key]
    path = p/"starts.npz"
    with path.open("xb") as f:
        np.savez(f, **origins)
    plan = dict(base=BASE, release=LOCK, inputs=records, starts=sha256(path),
                neutral=sha256(p/"neutral.json"), count=dict(count), qualified=sorted(qualified),
                rows=design(), roles=list(ROLES), training_steps=0)
    write(p/"plan.json", plan)
    print("FROZEN", digest(plan), sha256(p/"plan.json"))


def load():
    p = root()
    plan = load_json(p/"plan.json")
    check(plan["base"] == BASE and plan["release"] == LOCK and plan["training_steps"] == 0
          and plan["rows"] == design() and plan["roles"] == list(ROLES)
          and plan["starts"] == sha256(p/"starts.npz")
          and plan["neutral"] == sha256(p/"neutral.json"), "changed design")
    originals = read_npz(p/"starts.npz")
    check(set(originals) == set(plan["inputs"]) == {r["prefix"] for r in plan["rows"]}, "start ids")
    for key, x in originals.items():
        meta = plan["inputs"][key]
        check(meta["key"] == CHOSEN[int(key[1:])-1] and fingerprint(x) == meta["history"],
              "unverified bytes")
    return p, plan, originals


def run(role):
    p, plan, inputs = load()
    target = p/role
    target.mkdir(exist_ok=False)
    base, src, entry = runtime(role)
    # The inherited plan hash identifies R12 only. Bind this new schedule separately.
    write(target/"context.json", dict(inherited=base, design=digest(plan), base=BASE))
    with session(role, target, src, entry) as conn:
        capture(conn, role, target, plan["rows"], inputs, base, step=10)
    write(target/"complete.json", {k: sha256(target/(k+".json"))
                                  for k in ("context", "responses", "startup")})


def verified(role, plan):
    dest = root()/role
    meta = load_json(dest/"context.json")
    done = load_json(dest/"complete.json")
    check(done == {k: sha256(dest/(k+".json")) for k in ("context", "responses", "startup")},
          "changed replay")
    obj = load_json(dest/"responses.json")
    check(meta == dict(inherited=obj["identity"], design=digest(plan), base=BASE)
          and obj["identity"] == runtime(role)[0], "binding")
    check(list(obj["rows"]) == [r["case_id"] for r in plan["rows"]], "response order")
    return dest, obj


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("stage", choices=("freeze", *ROLES))
    job = arg.parse_args().stage
    freeze() if job == "freeze" else run(job)
