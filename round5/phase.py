"""Training-only phase supervision from approved parent-local rotations.

Average velocities at unrelated phases cancel. Mark opposite extrema within a
continuous training phrase, without moving the lower body or handing a sample to
the generator. Only the salience and two local pose observations are supervised.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from round1.adapter import GROUPS, JOINT_GROUPS
from round1.codec import check, decode201, read_npz, sha256
from round3.metrics import norm, runs, smooth
from .clean import digest, project

TARGETS = ("wave_r", "wave_l", "clap", "shake", "nod", "open")


def extrema(y, available=None):
    """Select robust opposite phases in *one* interval; no stitching across gaps."""
    spans = [(0, len(y))] if available is None else runs(available)
    candidates = []
    for a, b in spans:
        if b-a < 9:
            continue
        u = y[a:b]
        i, j = np.percentile(u, [3, 97])
        left = a+int(np.argmin(np.abs(u-i)))
        right = a+int(np.argmin(np.abs(u-j)))
        if abs(right-left) >= 3:
            candidates.append((j-i, left, right))
    return max(candidates, default=None)


def landmark(x, rest, key):
    """No evaluation prefixes, labels, predictions or thresholds are read here."""
    a = decode201(x, rest)
    j, q = [a[k][38:].astype(float) for k in ("joints", "pose_mats")]  # after the 18f approach
    chest = q[:, 0] @ q[:, 3] @ q[:, 6] @ q[:, 9]
    p = smooth((j-j[:, 9:10]) @ chest)
    if key in ("shake", "nod"):
        r = q[:, 12] @ q[:, 15]
        angles = smooth(Rotation.from_matrix(r @ r[:1].transpose(0, 2, 1)).as_rotvec())
        pair = extrema(angles[:, int(key == "shake")])
    elif key.startswith("wave_"):
        k = int(key.endswith("_r"))
        arm = p[:, 20+k]-p[:, 16+k]
        active = (arm[:, 1] > -.10) & (p[:, 20+k, 1] > p[:, 18+k, 1])
        pair = extrema(arm[:, 0], active)
    elif key == "clap":
        pair = extrema(norm(p[:, 20]-p[:, 21]))
    elif key == "open":
        v = p[:, 20:22]-p[:, 16:18]
        reach = (v[..., 0]*[1., -1.]).min(1) - np.maximum(-v[..., 1], 0.).max(1)*.60
        peak = int(np.argmax(reach))
        pair = float(reach[peak]), peak, peak
    else:
        return None
    if pair is None:
        return None
    strength, i, k = pair
    return [int(i+38), int(k+38)], float(strength)


def build():
    from round3.protocol import PACK, load_json, write
    from round4.prepare import PARENT
    check(sha256(PACK/"round3.json") == PARENT, "training manifest mismatch")
    data = load_json(PACK/"round3.json")
    check(sha256(PACK/"rest.npy") == data["rest_sha256"], "rest joints mismatch")
    rest = np.load(PACK/"rest.npy", allow_pickle=False)
    sources = {r["id"]: r for r in data["records"]}
    entries = {}
    for r in sources.values():
        if r["pool"] != "implicit":
            continue
        sid, action = r["id"], r["action"]
        donor = sources[r["parents"][1]]
        check(r["split"] == donor["split"] == "train" and donor["pool"] == "local"
              and donor["action"] == action and r["prefix"] == 20, "unapproved auxiliary label")
        path = PACK/"features"/(sid+".npz")
        check(sha256(path) == r["sha256"], "bad source hash")
        x = read_npz(path)["hy"]
        mark = landmark(x, rest, action)
        if mark is None:
            continue
        frames, strength = mark
        groups = [GROUPS.index(g) for g in donor["parts"]]
        check(groups and set(groups) <= {2, 3, 4}, "no support allowed in a local label")
        approved = [k for k in range(12, 22) if JOINT_GROUPS[k] in groups]
        entries[sid] = dict(source=sid, donor=donor["id"], frames=frames, parts=approved,
                            strength=strength, action=action, sha256=r["sha256"])
    for key in TARGETS:
        group = [r for r in entries.values() if r["action"] == key]
        strengths = [r["strength"] for r in group]
        # Use the stronger half as a phase *auxiliary*. All paired clips, including
        # subtle actions, still provide original flow-matching supervision.
        median = float(np.median(strengths))
        for r in group:
            r["use"] = r["strength"] >= median
        print(key, len(group), len({r["donor"] for r in group}),
              sum(x["use"] for x in group), round(median, 4))
        check(len(group) >= 20, "inadequate train-only source coverage")
    write(project()/"phases.json", dict(parent=PARENT, items=entries, digest=digest(entries)))
    print("LABELS", len(entries), digest(entries))


if __name__ == "__main__":
    build()
