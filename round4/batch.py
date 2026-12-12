"""Retain Round 3 group quotas. Window count must not set the replay ratio."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from round1.codec import check, sha256, read_npz
from round1.prepare import load_json
from round3.batch import Stream, load_pack
from round3.compose import H
from .prepare import PARENT, TAILS
from .windows import digest, POOLS, RISE, EXPRESS

DATA = "d7ae5c956c4f14151fdaee66289ed6f260e992723333244d8d684bae1f22d343"


def load_data(dataset, frozen, pack, windows):
    source = load_pack(dataset, frozen, pack, PARENT)
    path = windows/"round4.json"
    check(sha256(path) == DATA, "wrong windows manifest")
    manifest = load_json(path)
    check(manifest["parent"] == PARENT and manifest["tail_index"] == TAILS and
          all(sha256(Path(__file__).with_name(k+".py")) == v
              for k, v in manifest["source_code"].items()), "recipe changed")
    originals = {r["id"]: r for r in source}
    table = [r for r in source if r["pool"] not in POOLS]
    observed, pairs = {}, defaultdict(set)
    for v in manifest["records"]:
        if not v["accepted"]:
            continue
        r = originals[v["source"]]
        k = r["pool"]
        n = v["future"]
        sid = r["id"]
        name = sid+"_"+str(n)
        check(k in POOLS and v["pool"] == k and v["id"] == name and 90 <= n <= 180
              and v["parent"] == (r["paired"] or sid) and r["prefix"] == H
              and (v["derived"] or k in RISE and v["mode"] == "native"), "source mismatch")
        if sid not in observed:
            observed[sid] = digest(read_npz(pack/"features"/(sid+".npz"))["hy"][:H])
        f = windows/"windows"/(name+".npy")
        check(sha256(f) == v["sha256"], "training window digest")
        x = np.load(f, allow_pickle=False)
        check(x.shape == (n+H, 201) and np.isfinite(x).all()
              and digest(x[:H]) == v["history"] == observed[sid], "history or length changed")
        if r["paired"]:
            pairs[r["paired"], n].add(k)
        table.append(dict(r, id=name, segment=sid, frames=n+H, derived=v["derived"],
                          mode=v["mode"], sha256=v["sha256"]))
    check(len(table) == len({r["id"] for r in table}) and
          all(p == set(EXPRESS) | {"rise_pair", "still_pair"} for p in pairs.values()) and
          {n for _, n in pairs} == set(range(90, 181)), "incomplete training data")
    return table


class WindowStream(Stream):
    def __init__(self, root, windows, rows, stats, seed, device="cuda"):
        super().__init__(root, rows, "hy", stats, seed, device)
        self.windows = windows

    def motion(self, row):
        if "segment" not in row:
            return super().motion(row)
        sid = row["id"]
        if sid not in self.cache:
            a = np.load(self.windows/"windows"/(sid+".npy"), allow_pickle=False)
            x = (a-self.center)/self.scale
            x[:, ~self.enabled] = 0.
            self.cache[sid] = x
        return self.cache[sid]
