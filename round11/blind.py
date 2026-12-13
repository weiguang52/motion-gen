"""Private, balanced allocation and independent serial HTTP acquisition.

The rendering program receives only projected anonymous pairs. The mapping
and individual motion archives must never be included in the public package.
"""
import argparse
from collections import Counter, defaultdict
import secrets

import numpy as np

from round1.codec import check, sha256, read_npz, decode201
from round3.protocol import load_json, write
from round4.baselines import datasets
from round4.evidence import score
from round5.rig import rebase
from round5.recheck import from_npy
from round9.bridge import fingerprint
from .challenge import frozen
from .onset import observe, stats
from .paths import root, SEEDS, code


def allocate(rows, rng):
    groups = defaultdict(list)
    for row in rows:
        groups[row["action"]].append(row["case_id"])
    draws = []
    for seed in SEEDS:
        for items in groups.values():
            check(len(items) == 8, "block size")
            order = list(items)
            rng.shuffle(order)
            draws.extend(dict(seed=seed, case=k, right=i < 4) for i, k in enumerate(order))
    rng.shuffle(draws)
    return {f"{i:03d}": row for i, row in enumerate(draws, 1)}


def pairing(plan, create=False):
    folder = root()/"private"
    file = folder/"sides.json"
    if create:
        folder.mkdir(mode=0o700)
        write(file, dict(plan=plan["plan"], pairs=allocate(plan["rows"], secrets.SystemRandom())))
        file.chmod(0o600)
    check(file.stat().st_mode & 0o077 == 0, "blind assignment must remain private")
    obj = load_json(file)
    pairs = obj["pairs"]
    rows = {r["case_id"]: r["action"] for r in plan["rows"]}
    eligible = {(k, s) for k in rows for s in SEEDS}
    count = Counter((rows[v["case"]], v["seed"], v["right"]) for v in pairs.values())
    check(obj["plan"] == plan["plan"] and len(pairs) == len(eligible) and
          set(pairs) == {f"{i:03d}" for i in range(1, 1+len(eligible))} and
          {(d["case"], d["seed"]) for d in pairs.values()} == eligible and
          all(type(d["right"]) is bool for d in pairs.values()) and set(count.values()) == {4},
          "incomplete blind blocks")
    return pairs, sha256(file)


def capture(session, url, request, role, past, dest):
    from .binding import lock
    identity = load_json(dest/"identity.json")
    plan = frozen()
    check(lock()["blind_key_commit"] == pairing(plan)[1] and role.split("_")[0] in ("r8","r11"),
          "unexpected blind state")
    directory = root()/"private"/role
    directory.mkdir(exist_ok=False)
    files = {}
    for r in plan["rows"]:
        key, pid, n = r["case_id"], r["prefix_id"], r["future_frames"]
        h = past[pid]
        row = dict(text=r["prompt"], num_frames=n, seed=r["seed"], prefix=pid)
        resp = request(session, url, row, {pid: h}, role, hit=None, capture=True)
        info = resp["segment_meta"][0]
        check(info["history_origin"] and info["prefix_frames"] == 20 and info["seed"] == r["seed"]
              and info["adapter"] == identity["adapter"] and info["guidance_scale"] == 5.
              and resp["text"] == [[r["prompt"]]] and not info["response_cache"], "wrong response")
        native, rig, _, err = from_npy(resp, h["rest_joints"])
        shown = rebase(h["hy"], h["rest_joints"], rig)[0]
        check(err < .0001 and len(shown) == 20 and len(native) == n, "wrong blind FK")
        path = directory/(key+".npz")
        with path.open("xb") as f:
            np.savez(f, native=native, rest=rig, past=shown)
        files[key] = dict(source=fingerprint(h["hy"]), sha256=sha256(path), error_mm=float(err*1000))
    write(directory/"received.json", dict(plan=plan["plan"], role=role, files=files,
          lock=sha256(root()/"selection.json"), identity=sha256(dest/"identity.json")))
    print("BLIND_CAPTURED", role, len(files), flush=True)


def check_clip(z, task, h):
    expected = rebase(h["hy"], h["rest_joints"], z["rest"])[0]
    check(len(z["native"]) == task["future_frames"] and np.array_equal(expected, z["past"]),
          "blind prefix changed")
    x = np.concatenate((z["past"], z["native"]))
    # Only import the seam and seated criteria from the old scorer.
    baseline = score(x, dict(task, condition="hold"), z["rest"])
    j = decode201(x, z["rest"])["joints"][20:]
    travel = np.linalg.norm(j[:, 20:22]-j[:1, 20:22], axis=-1)
    return dict(seam=bool(baseline["seam_ok"]), floor=bool(baseline["floor"]),
                wrist_cm=float(np.max(travel)*100.), shoulder=observe(x, z["rest"]))


def audit(verify):
    from .binding import lock
    plan = frozen()
    check(lock()["blind_key_commit"] == pairing(plan)[1], "different mapping")
    past = datasets()[1]
    result = {}
    for version in (8, 11):
        for seed in SEEDS:
            role = f"r{version}_{seed}"
            path = root()/"private"/role
            doc = load_json(path/"received.json")
            trial = "blind8" if version == 8 else "http"
            check(doc["plan"] == plan["plan"] and doc["lock"] == sha256(root()/"selection.json")
                  and doc["identity"] == sha256(root()/trial/role/"identity.json")
                  and doc["role"] == role and set(doc["files"]) == {r["case_id"] for r in plan["rows"]},
                  "wrong blind source")
            scores = []
            for r in plan["rows"]:
                k = r["case_id"]
                f = path/(k+".npz")
                h = past[r["prefix_id"]]
                check(sha256(f) == doc["files"][k]["sha256"]
                      and doc["files"][k]["source"] == fingerprint(h["hy"]), "unpaired blind clip")
                scores.append(check_clip(read_npz(f), r, h))
            result[role] = dict(n=len(scores), **{k: sum(r[k] for r in scores) for k in ("seam", "floor")},
                                wrist_cm=round(float(np.median([r["wrist_cm"] for r in scores])), 3),
                                shoulder=stats([r["shoulder"] for r in scores]),
                                source=sha256(path/"received.json"))
            print("BLIND", role, len(scores), result[role]["seam"], result[role]["floor"],
                  result[role]["shoulder"]["release_events"], result[role]["wrist_cm"])
    dest = root()/"blind_metrics.json"
    doc = dict(received=result, semantics=None, plan=plan["plan"], code=code("blind"))
    check(dest.exists() == verify, "initial audit or --verify required")
    if verify:
        check(doc == load_json(dest), "changed blind motion summaries")
    else:
        write(dest, doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--allocate", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.allocate:
        pairs, commitment = pairing(frozen(), True)
        print("SEALED", len(pairs), commitment)
    else:
        audit(a.verify)
