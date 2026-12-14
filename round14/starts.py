"""Score only the last 20 frames. Never inspect continuation outcomes when choosing starts."""
from pathlib import Path
import os
import subprocess

import numpy as np
import torch

from round1.benchmark import actor, mapping, token
from round1.codec import check, decode201, read_npz, sha256, RIG_SHA256
from round3.metrics import posture, norm
from round3.protocol import DATA, load_json
from round5.rig import rebase
from round6.plane import rot
from round9.bridge import fingerprint
from round12.histories import candidate, excluded, rigs
from round13.attitude import measure
from round13.body import Body

BASE = "4388b2b26b7193a84b2a9dbe29c48be1282a2473"
LOCK = "ea0c5681fb7882c799af3575f9972223727f3efea0c202ae9d6c80beb009b8fd"


def root():
    p = Path(os.environ["K14"]).resolve()
    lock = Path(os.environ["R13_LOCK"]).resolve()
    scratch = Path(os.environ["K13"]).resolve()
    check(p.parent == lock.parent == scratch.parent and p.name.startswith("round14_")
          and scratch != lock and p.is_dir() and sha256(lock/"release.sha256") == LOCK,
          "wrong experiment roots or R13 release")
    subprocess.run(["git", "diff", "--quiet", BASE, "--", "serve",
                    *["round"+str(i) for i in range(1, 14)]],
                   cwd=Path(__file__).resolve().parents[1], check=True)
    return p


def pool(out, ref, show, counts):
    check(load_json(DATA/"build_audit.json")["geometry_model_sha256"] == RIG_SHA256, "272 rig")
    blocked, seen, _ = excluded()
    rows = mapping(DATA)
    train = {token(r["source_group"]) for r in rows if r["split"] == "train"}
    people = {actor(r) for r in rows if r["split"] == "train"}
    ids = {s: set((DATA/(s+".txt")).read_text().split()) for s in ("train", "val", "test")}
    for r in rows:
        sid, s = r["id"], r["split"]
        g, a, n = token(r["source_group"]), actor(r), int(r["frames"])
        if (s not in ("val", "test") or r["mirrored"].lower() != "false" or n < 60
                or float(r["fps"]) != 30. or g in train or g in blocked or a in seen):
            continue
        counts["real"] += 1
        check(sid.isdigit() and sid in ids[s] and sid not in ids["train"], "split")
        f = DATA/"new_joint_vecs"/(sid+".npy")
        x = np.load(f, allow_pickle=False, mmap_mode="r")
        check(x.shape == (n, 272), "length")
        pair = candidate(x[-20:], ref, show)
        if pair:
            counts["standing"] += 1
            yield "H"+sid, pair[0], dict(group=g, actor=a, train_actor=a in people, split=s,
                                         raw=fingerprint(x[-20:]), source=sha256(f), end=n)
    rec = load_json(out/"neutral.json")
    check(rec["data"] == sha256(out/"neutral.npz"), "changed neutral source")
    gen = read_npz(out/"neutral.npz")
    check(len(gen) == len(rec["prompts"]) == 80, "incomplete sample pool")
    for r in rec["prompts"]:
        counts["generated"] += 1
        key = r["case_id"]
        # Raw Lite motion uses the native display template. Recompute relative FK on conversion.
        hy = rebase(gen[key], show, ref)[0]
        yield key, hy, dict(seed=r["seed"], text=r["prompt"], raw=fingerprint(gen[key]),
                            source=rec["data"], end=90)


def observe(hy, ref, show, body):
    check(hy.shape == (20, 201) and np.isfinite(hy).all(), "nonfinite start")
    p, j = rebase(hy, ref, show)
    if not all(posture(x)[1].all() for x in (j, decode201(hy, ref)["joints"])):
        return None
    a = measure(p, show)
    f = torch.tensor(p[None])
    y = (body.low(body.world(rot(f)))[0]+f[0, :, 1:2]+body.rest[0, 1]).numpy()*100
    foot = y[:, :2]
    arms = j[:, 20:22]-j[:, 16:18]
    stride = norm(j[:, [7,8,10,11]]-j[:1, [7,8,10,11]]).max()*100
    wrists = j[:, 20:22]-j[:, :1]
    speed = lambda v: norm(np.diff(v, axis=0)).mean()*3000.
    values = [*abs(a[:, :6]).max(0), stride, -arms[:, :, 1].max()*100,
              norm(arms[:, :, [0,2]]).max()*100, foot.min(), foot.max(), np.ptp(foot, axis=0).max(),
              speed(j[:, 0]), speed(wrists), a[:, 10].min(), a[:, 10].max(),
              norm(wrists-wrists[:1]).max()*100, y.min(), np.ptp(foot)]
    fields = "roll pitch hip_roll hip_pitch shoulder com foot_drift drop reach lo hi range " \
             "v wrist width max_width arm_drift minimum span"
    return dict(zip(fields.split(), map(float, values)), first=a[0, :4].tolist(),
                last=a[-1, :4].tolist(), sole=foot.min(0).tolist(), top=foot.max(0).tolist())
