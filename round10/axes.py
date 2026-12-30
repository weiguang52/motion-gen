"""SOMA wrist bind correction from neutral anatomy, before local mirroring.

The two terminal joints have no children in the 22-body skeleton. A 22-point
FK comparison cannot see a twist of their coordinate frames. Use hand-local
rest offsets, never a sampled pose, a caption or a generated example.
"""
import argparse
from pathlib import Path
import os

import numpy as np

from round1.codec import check, sha256, rot6d_to_matrix
from round3.protocol import PACK, load_json, write
from round5.clean import digest
from round6.plane import SOURCE
from round8.quality import kinematics
from .sources import root, converters
from .data import donors, validate


def basis(index, little, ray):
    """Signed anatomical bind triad of a uniform rig, preserving its long axis."""
    u = np.array([float(np.sign(ray[0])), 0., 0.])
    check(abs(ray[0]) > 3*max(abs(ray[1]), abs(ray[2])), "ambiguous hand axis")
    distal = index-little
    i = 1+np.argmax(np.abs(distal[1:]))
    check(abs(distal[i]) > 2*np.linalg.norm(np.delete(distal, i)), "ambiguous transverse axis")
    side = np.eye(3)[i]*np.sign(distal[i])
    return np.stack((u, side, np.cross(u, side)), axis=-1)


def transfer(skeleton, target, side):
    prefix = ("LeftHand", "RightHand")[side]
    j = 20+side
    w = skeleton.ids[j]
    def src(joint):
        site = skeleton.names.index(prefix+joint+"1")
        check(skeleton.parents[site] == w, "unexpected digit hierarchy")
        return skeleton.offsets[site]
    src_frame = basis(src("Index"), src("Pinky"), src("Middle"))
    ids = np.array([22, 28, 25])+15*side
    dest_frame = basis(*(target[ids]-target[j]))
    return src_frame @ dest_frame.T


def agreement(x, mask, rest):
    q, p = kinematics(x, mask, rest)
    u, v = q[:, 8, :, 1], -q[:, 9, :, 1]
    gap = np.linalg.norm(p[:, 8]-p[:, 9], axis=-1)
    active = gap < np.percentile(gap, 40)
    check(active.any(), "no approach")
    return float(np.median((u*v).sum(1)[active]))


def rebuild(create):
    dest = root()/"wrists"
    if create:
        dest.mkdir(exist_ok=False)
    rig = Path(os.environ["HYROOT"])/"scripts/gradio/static/assets/dump_wooden/j_template.bin"
    check(sha256(rig) == SOURCE["j_template"], "different hand rig")
    target = np.fromfile(rig, np.float32).reshape(-1, 3).astype(float)
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    importer, _ = converters()
    rows, old, corrected = [], [], []
    for r, x, mask in donors():
        if r.get("db") != "bo":
            continue
        check(r["raw"] == sha256(r["path"]), "changed raw observation")
        m = importer.read_bvh(Path(r["path"]))
        raw_basis = importer.alignment(m, rest)
        a, b = r["segment"]
        check(m.fps == 120 and len(m.world[::4][a:b]) == len(x), "clock mismatch")
        y = x.copy().reshape(-1, 10, 6)
        corrections, err = {}, []
        for s in range(2):
            if not mask[8+s]:
                continue
            rot = transfer(m, target, s)
            fix = raw_basis[20+s].T @ rot
            check(np.allclose(fix.T@fix, np.eye(3)) and np.linalg.det(fix) > .99999,
                  "improper wrist frame")
            wrist = rot6d_to_matrix(y[:, 8+s]) @ fix
            # Check against the absolute source orientations, independent
            # of the compact six-channel conversion.
            fore = m.world[::4][a:b, m.ids[18+s]] @ raw_basis[18+s]
            hand = m.world[::4][a:b, m.ids[20+s]] @ rot
            err.append(float(np.max(abs(fore@wrist-hand))))
            y[:, 8+s] = wrist[:, :, :2].reshape(-1, 6)
            corrections[str(s)] = fix.tolist()
        y = y.reshape(x.shape)
        validate(y, mask)
        check(np.array_equal(x[:, :48], y[:, :48]) and max(err) < 2.e-5 and
              np.array_equal(kinematics(x, mask, rest)[1], kinematics(y, mask, rest)[1]),
              "unexpected trajectory or tensor drift")
        report = {}
        if r["key"] == "clap":
            old.append(agreement(x, mask, rest))
            corrected.append(agreement(y, mask, rest))
            report.update(before=old[-1], after=corrected[-1])
        path = dest/(r["id"]+".npy")
        if create:
            with path.open("xb") as f:
                np.save(f, y, allow_pickle=False)
        check(np.array_equal(np.load(path, allow_pickle=False), y), "wrist replay")
        rows.append(dict(id=r["id"], fix=corrections, max_err=max(err), sha256=sha256(path), **report))
    check(len(rows) == 98 and len(old) == 47, "incomplete hand audit")
    spec = dict(rows=rows, source=sha256(Path(__file__)), digest=digest(rows), hand=sha256(rig),
                before=float(np.median(old)), after=float(np.median(corrected)),
                max_error=max(r["max_err"] for r in rows),
                parent=sha256(root()/"donors/manifest.json"))
    f = dest/"manifest.json"
    if create:
        write(f, spec)
    check(load_json(f) == spec, "changed bind audit")
    print("REBUILT_WRISTS", len(rows), spec["max_error"], spec["before"], spec["after"], sha256(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    rebuild(p.parse_args().freeze)
