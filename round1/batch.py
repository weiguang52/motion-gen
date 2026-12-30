"""Same ordered clips, windows, clock and mask decisions for both model arms."""
from collections import Counter
import hashlib
import json
import re

import numpy as np
import torch

from .adapter import GROUPS, known_mask
from .benchmark import CASES_DIGEST, verify
from .codec import check, read_npz, sha256, RIG_SHA256
from .prepare import BLOCK, LOWER, load_json


def load_pack(dataset, frozen, root):
    _, sources = verify(dataset, frozen)
    held = {s[k] for s in sources for k in ("group", "actor")}
    m = load_json(root/"manifest.json")
    check(m["license_scope"] == "noncommercial_research" and m["version"] == "round1_train_v1"
          and m["rig_sha256"] == RIG_SHA256 and m["frozen_sha256"] == CASES_DIGEST
          and sorted(held) == m["held"], "pack identity")
    rows = m["records"]
    check(rows and len({r["group"] for r in rows}) == len({r["id"] for r in rows}) == len(rows),
          "duplicate training source")
    check(Counter(r["pool"] for r in rows) == m["counts"], "pack counts")
    for row in rows:
        check(row["split"] == "train" and row["group"] not in held and row["actor"] not in held
              and row["license_scope"] == m["license_scope"], "training leak")
        check(row["pool"] in ("local", "floor", "full_replay", "gesture_replay", "floor_replay")
              and not BLOCK.search(row["text"]), "source class")
        check(re.fullmatch(r"[0-9]{6}|MX[0-9]+|IH_P[12]_[0-9]+", row["id"]), "source id")
        extra = not row["id"].isdigit()
        check(extra == (row["pool"] in ("local", "floor")) and (not extra or m["approval_sha256"]),
              "unreviewed supplement")
        check(bool(row["parts"]) == (row["pool"] == "local"), "missing local-only mask")
        if row["parts"]:
            known_mask(201, row["parts"])
            check(not LOWER.search(row["text"]), "local text leaks body posture")
        path = root/"features"/(row["id"]+".npz")
        check(sha256(path) == row["sha256"], "training sample changed")
    return rows


class Stream:
    """Shuffled source cycles with no duplicate source per cycle, no repeated short-clip quota."""
    def __init__(self, root, rows, arm, stats, seed, frames, device):
        self.rows, self.arm, self.device = rows, arm, device
        self.rng = np.random.default_rng(seed)
        self.frames = frames
        self.queue = []
        self.chain = hashlib.sha256()
        self.counts, self.exposure = Counter(), Counter()
        self.ids = set()
        self.dim = 201 if arm == "hy" else 272
        mean, std = (np.load(stats/name, allow_pickle=False).astype(np.float32).reshape(-1)
                     for name in ("Mean.npy", "Std.npy"))
        check(mean.shape == std.shape == (self.dim,) and np.isfinite(mean).all()
              and np.isfinite(std).all() and (std >= 0).all(), "normalization")
        self.stats = [sha256(stats/file) for file in ("Mean.npy", "Std.npy")]
        self.enabled = std >= (1e-3 if arm == "hy" else 1e-8)
        self.center, self.scale = mean, np.where(self.enabled, std, 1.)
        self.root = root

    def next_index(self):
        if not self.queue:
            self.queue = list(self.rng.permutation(len(self.rows)))
        return int(self.queue.pop())

    def batch(self, size):
        x = np.zeros((size, self.frames, self.dim), np.float32)
        valid = np.zeros((size, self.frames), bool)
        groups = torch.ones((size, self.frames, len(GROUPS)), dtype=torch.bool)
        lengths = np.zeros(size, np.int64)
        states = np.zeros((size, 3), np.float32)
        policy = np.zeros_like(states)
        indices = []
        items = []
        for i in range(size):
            idx = self.next_index()
            indices.append(idx)
            row = self.rows[idx]
            sid = row["id"]
            z = read_npz(self.root/"features"/(sid+".npz"))
            for k, d in (("hy", 201), ("v2", 272)):
                check(z[k].shape == (row["frames"], d) and np.isfinite(z[k]).all(), "feature shape")
            n = min(self.frames, row["frames"])
            start = int(self.rng.integers(0, row["frames"]-n+1))
            stop = start+n
            x[i, :n] = (z[self.arm][start:stop]-self.center)/self.scale
            x[i, :, ~self.enabled] = 0.
            valid[i, :n] = True
            length = min(n//2, int(self.rng.choice([0, 10, 20, 20, 30])))
            lengths[i] = length
            parts = row["parts"]
            if row["pool"] == "gesture_replay" and self.rng.random() < .55:
                parts = ["left_arm", "right_arm", "head"]
            groups[i] = known_mask(self.dim, parts)
            masked_interval = None
            if parts:
                self.counts["local_mask"] += 1
            else:
                if self.rng.random() < .35:
                    a = int(self.rng.integers(length, n-4))
                    b = min(a+int(self.rng.integers(5, 25)), n)
                    g = int(self.rng.integers(0, 5))
                    groups[i, a:b, g] = False
                    masked_interval = (a, b, g)
                    self.counts["time_mask"] += 1
                # State uses observed history only, no future pose or end-of-clip summary.
                if length:
                    pose = z["v2"][start+length-1, 8:74].reshape(22, 3)
                    height = pose[0, 1]
                    seated = (height < .275 and pose[15, 1]-height > .285
                              and pose[[4, 5], 1].min()-height > -.165)
                    states[i, 2 if seated else (1 if height > .65 else 0)] = 1.
                lower_text = row["text"].lower()
                switch = re.search(r"\b(sit[s]? down|stands? up|gets? up|rises?|rising)\b", lower_text)
                stay = re.search(r"\b(remains?|stays?|while seated|sitting)\b", lower_text)
                policy[i, 2 if switch else (1 if stay else 0)] = 1.
            item = [sid, start, stop, length, parts, masked_interval]
            self.chain.update((json.dumps(item)+"\n").encode())
            items.append(item)
            self.ids.add(sid)
            self.counts[row["pool"]] += 1
            self.counts["history" if length else "no_history"] += 1
            self.exposure[row["pool"]] += n-length
        tensors = [torch.as_tensor(a, device=self.device) for a in
                   (x, valid, groups, lengths, states, policy, self.enabled)]
        return indices, tensors, items
