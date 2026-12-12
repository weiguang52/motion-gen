"""The same 32 draws, effective lengths and pre-noise masks in both processes."""
from collections import Counter, defaultdict
import hashlib
import json
import re

import numpy as np
import torch

from round1.adapter import GROUPS, known_mask, channels
from round1.benchmark import verify, CASES_DIGEST, mapping, token
from round1.codec import check, read_npz, sha256, RIG_SHA256
from round1.prepare import load_json
from .prepare import SCHEMA, SCOPE, OLD_HASH, input_digest, SUPPORT
from .intent import route, policy_index, CHANGE, EXPRESS, QUIET

SLOTS = {"full_replay": 10, "gesture_replay": 5, "local": 2, "low": 1, "sit": 1,
         "rise": 2, "rise_pair": 2, "quiet": 2, "still_pair": 1, "implicit": 3, "explicit": 3}
MAX_VALID = 300


def load_pack(dataset, frozen, root, expected):
    check(sha256(root/"round3.json") == expected, "training pack changed")
    m = load_json(root/"round3.json")
    _, sources = verify(dataset, frozen)
    held = {s[k] for s in sources for k in ("actor", "group")}
    tests = {token(r["source_group"]) for r in mapping(dataset) if r["split"] != "train"}
    check(m["schema"] == SCHEMA and m["license_scope"] == SCOPE and m["previous_sha256"] == OLD_HASH
          and m["rig_sha256"] == RIG_SHA256 and m["frozen_sha256"] == CASES_DIGEST
          and sorted(held) == m["held"] and sha256(root/"rest.npy") == m["rest_sha256"],
          "wrong pack, rig or protocol")
    rows = m["records"]
    check(len(rows) == len({r["id"] for r in rows}) and set(SLOTS) == set(m["counts"])
          and m["counts"] == Counter(r["pool"] for r in rows), "mismatched counts")
    sources = {r["id"]: r for r in rows if not r["derived"]}
    paired = defaultdict(set)
    seen = {}
    for r in rows:
        k, sid, h = r["pool"], r["id"], r["prefix"]
        check(r["split"] == "train" and r["group"] not in held | tests and r["actor"] not in held
              and r["license_scope"] == SCOPE and re.fullmatch(r"[A-Za-z0-9_-]+", sid), "origin")
        check(r["derived"] == (k in {"implicit", "explicit", "still_pair"})
              and bool(r["parts"]) == (k == "local") and 0 <= h < r["frames"] <= MAX_VALID,
              "invalid window")
        check(route(r["text"], seated=h > 0, phase=r["phase"]) == r["intent"], "routing")
        f = root/"features"/(sid+".npz")
        check(sha256(f) == r["sha256"], "feature checksum")
        z = read_npz(f)
        for arm, d in (("v2", 272), ("hy", 201)):
            x = z[arm]
            check(x.shape == (r["frames"], d) and np.isfinite(x).all(), "feature shape")
            if r["parts"]:
                use = known_mask(d, r["parts"])[channels(d)].numpy()
                check(np.any(x[:, use]) and not np.any(x[:, ~use]), "local lower body leakage")
        pid = r["paired"]
        if pid:
            check(h == 20 and pid == r["parents"][0] and input_digest(z) == m["history"][pid]
                  and sources[pid]["pool"] == "rise_pair", "prefix mismatch")
            paired[pid].add(k)
            if k in ("explicit", "implicit"):
                check(len(r["parents"]) == 2 and sources[r["parents"][1]]["pool"] == "local"
                      and r["intent"] == EXPRESS and bool(SUPPORT.search(r["text"])) == (k == "explicit"),
                      "incorrect expression or source")
                key = (pid, r["action"])
                check(seen.setdefault(key, r["sha256"]) == r["sha256"], "paired target mismatch")
            else:
                check(r["intent"] == (CHANGE if k == "rise_pair" else QUIET), "wrong control")
    check(set(paired) == set(m["history"]) and all(
          v == {"explicit", "implicit", "rise_pair", "still_pair"} for v in paired.values()),
          "not all four branches")
    return rows


class Stream:
    def __init__(self, root, rows, arm, stats, seed, device="cuda"):
        self.rows, self.arm, self.device, self.root = rows, arm, device, root
        self.rng = np.random.default_rng(seed)
        self.index = defaultdict(list)
        for i, row in enumerate(rows):
            self.index[row["pool"]].append(i)
        self.queue = defaultdict(list)
        self.pending = []
        self.chain = hashlib.sha256()
        self.counts, self.exposure, self.labels = Counter(), Counter(), Counter()
        self.ids, self.cache = set(), {}
        self.dim = 201 if arm == "hy" else 272
        mean, std = (np.load(stats/name, allow_pickle=False).astype(np.float32).reshape(-1)
                     for name in ("Mean.npy", "Std.npy"))
        check(mean.shape == std.shape == (self.dim,) and np.isfinite(mean).all()
              and np.isfinite(std).all() and (std >= 0).all(), "invalid statistics")
        self.stats = [sha256(stats/file) for file in ("Mean.npy", "Std.npy")]
        self.enabled = std >= (1e-3 if arm == "hy" else 1e-8)
        self.center, self.scale = mean, np.where(self.enabled, std, 1.)
        self.mu, self.std, self.active, self.rest = [
            torch.as_tensor(a, device=device) for a in (mean, self.scale, self.enabled,
                np.load(root/"rest.npy", allow_pickle=False).astype(np.float32))]

    def next_index(self):
        if not self.pending:
            for k, size in SLOTS.items():
                for _ in range(size):
                    if not self.queue[k]:
                        self.queue[k] = list(self.rng.permutation(self.index[k]))
                    self.pending.append(int(self.queue[k].pop()))
            self.rng.shuffle(self.pending)
        return self.pending.pop()

    def motion(self, row):
        if row["id"] not in self.cache:
            with np.load(self.root/"features"/(row["id"]+".npz"), allow_pickle=False) as f:
                x = (f[self.arm]-self.center)/self.scale
                x[:, ~self.enabled] = 0.
            self.cache[row["id"]] = x
        return self.cache[row["id"]]

    def batch(self, size):
        indices = [self.next_index() for _ in range(size)]
        width = 360 if self.arm == "hy" else max(self.rows[i]["frames"] for i in indices)
        x = np.zeros((size, width, self.dim), np.float32)
        valid = np.zeros((size, width), bool)
        groups = torch.ones((size, width, len(GROUPS)), dtype=torch.bool)
        lengths = np.zeros(size, np.int64)
        states, policy = np.zeros((2, size, 3), np.float32)
        intents = np.zeros(size, np.int64)
        items = []
        for i, idx in enumerate(indices):
            r = self.rows[idx]
            n, h, k = r["frames"], r["prefix"], r["pool"]
            x[i, :n] = self.motion(r)
            valid[i, :n] = True
            parts = r["parts"]
            masked = None
            if k in ("gesture_replay", "full_replay"):
                if self.rng.random() < .30:
                    h = min(n//2, int(self.rng.choice([10, 20, 20, 30])))
                if self.rng.random() < (.25 if k == "gesture_replay" else .06):
                    variants = (["left_arm", "right_arm", "head"], ["left_arm", "right_arm"],
                                ["right_arm"], ["left_arm"], ["head"])
                    parts = variants[int(self.rng.integers(len(variants)))]
                elif self.rng.random() < .30:
                    a = int(self.rng.integers(h, n-4))
                    b = min(a + int(self.rng.integers(5, 25)), n)
                    g = int(self.rng.integers(0, 5))
                    groups[i, a:b, g] = False
                    masked = [a, b, g]
                    self.counts["time_mask"] += 1
            lengths[i] = h
            if parts:
                groups[i] = known_mask(self.dim, parts)
                self.counts["local_mask"] += 1
            else:
                if h:
                    # Position relative to feet is translation invariant for both codecs.
                    p = x[i, h-1]*self.scale+self.center
                    j = (p[135:] if self.arm == "hy" else p[8:74]).reshape(22, 3)
                    dh = j[0, 1]-j[[7, 8, 10, 11], 1].min()
                    seated = (dh < .275 and j[15, 1]-j[0, 1] > .265
                              and j[[4, 5], 1].min()-j[0, 1] > -.18)
                    states[i, 2 if seated else (1 if dh > .65 else 0)] = 1.
                intents[i] = r["intent"]
                policy[i, policy_index(r["intent"])] = 1.
            item = [r["id"], 0, n, h, parts, masked]
            self.chain.update((json.dumps(item)+"\n").encode())
            items.append(item)
            self.ids.add(r["id"])
            self.counts[k] += 1
            self.counts["history" if h else "no_history"] += 1
            if k in ("implicit", "explicit"):
                self.labels[r["action"]] += 1
            self.exposure[k] += n-h
        return indices, [torch.as_tensor(a, device=self.device) for a in
                         (x, valid, groups, lengths, states, policy, intents)], items
