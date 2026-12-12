"""Frozen R4 windows minus the verified incompatible replay list. Labels stay in training."""
from collections import Counter

import numpy as np
import torch

from round1.codec import check, sha256
from round3.protocol import CB, PACK, DATA as DATASET, load_json
from round4.baselines import OUT
from round4.batch import WindowStream, load_data
from round4.windows import EXPRESS
from .clean import project, filtered, digest
from .text import plan_text, word_features

DATA = "573c018fec8ee7b5fdd96b8e5b5d6bf65ac2ef0c0e62df64824acd919ee7a4f7"
AUDIT = "b780079bc37bf5d827bfc02947dabe394c2b8e8b86f198e7320b8e877c4df158"
LABELS = "2ac2505e299fa665685b0d921081bcff57d1069ce1c3961d4dff0164274ab85d"


def training_rows():
    path = project()/"replay.json"
    check(sha256(path) == AUDIT, "unexpected replay audit")
    rows = load_data(DATASET, CB/"frozen_v1", PACK, OUT/"data")
    use = filtered(rows, load_json(path)["records"])
    check(digest(use) == DATA, "clean data changed")
    result = []
    for row in use:
        prompt = row["text"]
        if row["pool"] in EXPRESS+("low",):
            _, prompt, _ = plan_text(prompt, True)
        result.append(dict(row, text=prompt))
    variants = Counter(r["text"] for r in result if r["pool"] == "implicit")
    check(len(variants) == 20 and variants == Counter(r["text"] for r in result
          if r["pool"] == "explicit"), "different action strings on a pair")
    return result


def phase_coefficients(x, frames):
    """Low-pass regression targets in physical rotation units, not source trajectories."""
    a, b = frames
    theta = np.arange(48)*np.pi/24.
    time = a+(b-a)*(.5-.5*np.cos(theta))
    axis = np.arange(len(x))
    values = np.stack([np.interp(time, axis, col) for col in x[:, 75:135].T], -1)
    # DC and symmetric harmonics only. The running student's own velocity
    # still carries nonperiodic detail and a distinct approach and release.
    return np.stack((values.mean(0), *((2*np.cos(i*theta)) @ values/len(time)
                                       for i in (1, 2)))).astype(np.float32)


class Stream(WindowStream):
    def __init__(self, rows, stats, seed, device="cuda"):
        super().__init__(PACK, OUT/"data", rows, stats, seed, device)
        path = project()/"phases.json"
        check(sha256(path) == LABELS, "different phase labels")
        marks = load_json(path)["items"]
        targets = np.zeros((len(rows), 3, 60), np.float32)
        parts = np.zeros((len(rows), 10), np.float32)
        supervise = np.zeros((len(rows), 2), bool)
        by_name, labels = {}, {}
        for r in rows:
            if r["pool"] == "implicit":
                by_name[(r["paired"], r["action"])] = r["segment"]
        self.id_index = {r["id"]: i for i, r in enumerate(rows)}
        for i, row in enumerate(rows):
            if row["pool"] not in EXPRESS:
                continue
            supervise[i, 0] = True
            sid = by_name[row["paired"], row["action"]]
            mark = marks.get(sid)
            if mark is None:
                continue
            check(row["parents"][1] == mark["donor"], "wrong donor")
            parts[i, np.array(mark["parts"])-12] = 1.
            if not mark["use"]:
                continue
            if sid not in labels:
                path = PACK/"features"/(sid+".npz")
                check(sha256(path) == mark["sha256"], "different movement labels")
                with np.load(path, allow_pickle=False) as file:
                    labels[sid] = phase_coefficients(file["hy"], mark["frames"])
            targets[i] = labels[sid]
            supervise[i, 1] = True
        eligible = {sid for sid in by_name.values() if sid in marks and marks[sid]["use"]}
        check(set(labels) == eligible and len(eligible) == 184, "incomplete auxiliary coverage")
        self.aux = tuple(torch.as_tensor(v, device=device) for v in (targets, parts, supervise))
        self.codes = sorted({r["text"] for r in rows if r["pool"] == "implicit"})
        self.exposed = int(supervise[:, 1].sum())
        dictionary = {r["text"]: word_features(r["text"]) for r in rows}
        self.lex = torch.tensor(np.stack([dictionary[r["text"]] for r in rows]), device=device)

    def attach(self, model, backbone, lookup):
        texts = torch.stack([backbone.text[lookup[p]][0].reshape(-1).float() for p in self.codes])
        words = torch.tensor(np.stack([word_features(p) for p in self.codes]))
        model.articulation.set_keys(texts.to(self.device), words.to(self.device))

    def auxiliary(self, items):
        idx = torch.as_tensor([self.id_index[r[0]] for r in items], device=self.device)
        return tuple(v.index_select(0, idx) for v in (*self.aux, self.lex))
