"""Offline review capsules. Quantize only the rendered positions. No pickle on the client."""

from common import *
from pathlib import Path
import base64, gzip, csv, collections
from round1.codec import PARENTS
from round3.metrics import geodesic
from paired import read
from score_base import task_family

focus = "P5 P4 L5 L4".split()
regression = "CR CL BR BL AR AL SR SL FSR FSL FTR FTL".split()
fields = "success wave lower both side_hold sustain opp_wave retained strict end_cm legs late_legs width_cm forward_frames outward_frames shoulder_deg_s seam_fail deep shoulder_fail release redirect axis key_id key_weight trust prior_top prior_weight original_trust pose_frac".split()


def shape(d, n):
    x = d["motion"][0].transpose(2, 0, 1).astype(float)
    axis = x[0, 16] - x[0, 17]
    axis[1] = 0.0
    axis /= np.linalg.norm(axis)
    base = x[0, 0].copy()
    base[1] = 0.0
    # 22 joints and four endpoints of short wrist-frame basis vectors.
    local = d["local_rot_mats"][0].astype(float)
    world = [d["global_orient"][0].astype(float)]
    for i in range(1, 22):
        world.append(world[int(PARENTS[i])] @ local[:, i])
    marks = np.stack([x[:, j] + 0.10 * world[j][:, :, k] for j in (20, 21) for k in (0, 1)], axis=1)
    points = np.concatenate((x, marks), axis=1)
    frame = np.stack([axis, [0.0, 1.0, 0.0], np.cross(axis, [0.0, 1.0, 0.0])], axis=1)
    y = (points - base) @ frame
    assert y.shape == (n, 26, 3) and np.max(abs(y)) < 8.0
    mm = np.rint(y * 500).astype(np.int16)
    step = np.diff(mm, axis=0, prepend=np.zeros_like(mm[:1]))
    blob = step.reshape(n, 78).T.copy().astype("<i2").tobytes()
    assert np.array_equal(
        np.frombuffer(blob, dtype="<i2").reshape(78, n).T.cumsum(axis=0), mm.reshape(n, 78)
    )
    speed = geodesic(local[1:, 16:18], local[:-1, 16:18]).max(axis=1) * 30.0
    return base64.b64encode(blob).decode(), int(speed.argmax() + 1), float(speed.max())


def pack(scope, selection=None):
    keys = selection or (
        focus
        if scope == "focus"
        else (
            regression
            if scope == "controls"
            else focus + regression + [q for q in prompts if q not in focus + regression]
        )
    )
    selected = {q: prompts[q] for q in keys}
    poses = []
    which = {}
    metrics = {}
    old_root = Path(os.environ["PRIOR"])
    ref = read("cases.csv")
    if scope != "all":
        # A small preview and a full report use the same stable presentation order.
        ref = [r for r in ref if r["q"] in selected]
        rank = {q: j for j, q in enumerate(keys)}
        ref.sort(
            key=lambda r: (
                int(r["frames"]),
                rank[r["q"]],
                arms.index(r["arm"]),
                seeds.index(int(r["seed"])),
            )
        )
    final = read("confirm_cases.csv") if scope in ("all", "focus") else []
    fresh_root = D / "arm6" / "control"
    third = []
    supplement = []
    if scope == "focus":
        from arm6_run import FRESH

        third = FRESH
        supplement = read(fresh_root / "signals.csv")
    old_rows = read(old_root / "cases.csv")
    seen = set()
    for root, records in [(D, ref), (D, final), (fresh_root, supplement), (old_root, old_rows)]:
        for v in records:
            q = v["q"]
            a = v["arm"]
            n = int(v["frames"])
            s = int(v["seed"])
            if q not in selected:
                continue
            if root == old_root:
                if a not in ("T", "RT") or q not in focus:
                    continue
                a += "0"
            buf = (root / "raw" / (v["key"] + ".npy")).read_bytes()
            assert hashlib.sha256(buf).hexdigest() == v["artifact"]
            d = check(buf, q, n, s)
            item, peak, rate = shape(d, n)
            if item not in which:
                which[item] = len(poses)
                poses.append(item)
            name_key = name(a, q, n, s)
            assert name_key not in seen
            seen.add(name_key)
            if rate + 0.02 < float(v["shoulder_deg_s"]):
                peak = 0
            metrics[name_key] = [which[item], peak] + [round(float(v[k]), 4) for k in fields]
    count = len(selected) * 2 * len(seeds) * 4
    oldcount = 40 * len(set(focus) & set(selected))
    freshcount = 80 * len(set(extra) & set(selected)) if final else 0
    third_count = 8 * len(selected) * len(third)
    assert len(seen) == count + oldcount + freshcount + third_count
    # Publish only the retrieved texts and generated prompts, no dataset or actor metadata.
    bank = json.loads(sorted((D / "logs").glob("r*/captions.json"))[-1].read_text())
    words = {
        i: bank[i]
        for k in ("key_id", "prior_top")
        for i in {int(z[fields.index(k) + 2]) for z in metrics.values()}
    }
    bundle = dict(
        x=metrics,
        poses=poses,
        seeds=seeds,
        extra=holdout if final else [],
        num=count,
        fresh=freshcount,
        names=["pose", "peak"] + fields,
        prompts=selected,
        lookup=words,
        groups={k: task_family(k) for k in selected},
        extra_q=[q for q in keys if q in extra and final],
        compare=[q for q in keys if q in focus],
    )
    if third:
        bundle.update(third=third, thirdCount=third_count)
    data = json.dumps(bundle, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    b = gzip.compress(data, compresslevel=6, mtime=0)
    assert gzip.decompress(b) == data
    print(scope, len(seen), len(poses), len(b), hashlib.sha256(b).hexdigest(), flush=True)
    return base64.b64encode(b).decode()


def publish(scopes):
    page = (D / "viewer.in.html").read_text()
    assert page.count("@@PAYLOAD@@") == 1
    for scope in scopes:
        payload = pack(scope)
        (D / (scope + ".b64")).write_text(payload)
        (D / (scope + ".html")).write_text(page.replace("@@PAYLOAD@@", payload))


if __name__ == "__main__":
    publish(sys.argv[1:] or ("focus", "controls", "all"))
