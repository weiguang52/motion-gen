"""Score only locally generated, integrity-checked responses from the private worker."""

from score_base import *
from round1.codec import sha256
from round3.metrics import span as runspan
from round8.data import parent, TEXT

study, rig = rigs()
hist = np.load(sorted((D / "logs").glob("r*/histories.npz"))[0], allow_pickle=False)
captions = json.load(open(parent() / "teacher/manifest.json"))["captions"] + TEXT
origins = {k: rebase(hist[k], study, rig)[0] for k in hist.files}


def score_case(a, q, n, seed):
    k = name(a, q, n, seed)
    p = D / "raw" / (k + ".npy")
    t = json.loads((D / "tele" / (k + ".json")).read_text())
    buf = p.read_bytes()
    assert t["sha256"] == hashlib.sha256(buf).hexdigest() and k == t["case"] and t["text"] == prompts[q]
    assert t["seed"] == seed and t["n"] == n and t["q"] == q
    d = check(buf, q, n, seed)
    m = d["segment_meta"][0]
    assert m["sampling_steps"] == m["graph_replays"] == m["model_forward_calls"] == 16
    assert (
        not m["response_cache"]
        and m["prefix_frames"] == 20
        and m["history_origin"]
        and m["transfer"] == 0
    )
    x, display, norm, error = from_npy(d, study)
    assert np.array_equal(display, rig)
    safety, j, r = physical(np.concatenate([origins[t["prefix"]], x]), rig, m)
    wave = assess(d, q, n)
    direct = direction(j, r, int(wave["side"] == "R"))
    family = task_family(q)
    low, high, feet, _ = posture(j)
    pose = held(low, high) if q.startswith("F") else held(high, low)
    task = family
    if family in ("stand_core", "floor_core"):
        task = q.split("K")[-1]
        good = proximity(j, r, task) if task == "salute" else expression(j, r, task)
    elif family in ("front", "side"):
        good = direct["forward_frames" if family == "front" else "outward_frames"] >= 9
    elif family in ("end", "floor_end"):
        good = wave["both"]
    elif family == "sustain":
        good = wave["sustain"]
    else:
        good = wave["wave"]
    point_return = direct["forward_frames"] >= 9 and wave["lower"]
    normal = int(
        wave["both"]
        and not wave["side_hold"]
        and not wave["opp_wave"]
        and pose
        and not any(safety[k] for k in ("deep", "seam_fail", "shoulder_fail"))
    )
    strict = int(normal and wave["last10_low"])
    h = hashlib.sha256()
    for field in ("motion", "global_orient", "local_rot_mats", "native_rot6d", "transl"):
        h.update(d[field].tobytes())
    # Paired binary outcomes are never summed across different tasks.
    return dict(
        key=k,
        arm=a,
        q=q,
        group=family,
        task=task,
        frames=n,
        seed=seed,
        set="old" if seed in old else "new" if seed in new else "dev",
        prefix=t["prefix"],
        success=int(good and pose),
        criterion=int(good),
        strict=strict,
        clean_both=normal,
        front_low=int(point_return),
        retained=int(pose),
        **wave,
        **direct,
        **safety,
        fk_mm=round(error * 1000, 5),
        same_ref_mm=t.get("ref_mm", ""),
        redirect=t["changed"],
        axis=t.get("axis", 0),
        release=t["release"],
        prior_top=int(t["old_top"][0][0]),
        prior_weight=t["old_top"][0][1],
        key_id=t["top"][0][0],
        key_weight=t["top"][0][1],
        trust=t["confidence"],
        original_trust=t.get("pre_trust", t["confidence"]),
        part_l=t["part_l"],
        part_r=t["part_r"],
        motion_hash=h.hexdigest(),
        artifact=t["sha256"],
        prompt=prompts[q]
    )


def sec(q, a, n, rows):
    def num(key):
        return sum(int(y[key]) for y in rows)

    return dict(
        q=q,
        arm=a,
        seconds=n // 30,
        samples=len(rows),
        **{
            k: num(k)
            for k in "success criterion wave lower both clean_both strict last10_low side_hold sustain opp_wave wrong_only retained front_low seam_fail deep shoulder_fail".split()
        },
        **{
            "both" + str(c): sum(int(y["legs" + str(c)] >= 3 and y["lower"]) for y in rows)
            for c in (6, 10)
        },
        median_end_cm=round(float(np.median([y["end_cm"] for y in rows])), 2),
        worst_seam=max(y["seam_deg_s"] for y in rows),
        peak_shoulder=max(y["shoulder_deg_s"] for y in rows),
        lowest_mesh=min(y["min_cm"] for y in rows)
    )


def pilot():
    for n in (90, 180):
        print(n, "wave/lower/both/clean/strict/side/sus/goal;peak")
        for q in "P4 P5 L4 L5 SR SL FSR FSL FTR FTL CR CL DR DL BR BL HR HL AR AL".split():
            ac = []
            for a in ["U" + str(k) for k in range(8)]:
                s = [z for z in dev if (D / "tele" / (name(a, q, n, z) + ".json")).exists()]
                if len(s) == len(dev):
                    rows = [score_case(a, q, n, z) for z in s]
                    u = sec(q, a, n, rows)
                    ac.append(
                        a
                        + ":"
                        + "/".join(
                            str(u[k])
                            for k in "wave lower both clean_both strict side_hold sustain success".split()
                        )
                        + ";"
                        + str(int(u["peak_shoulder"]))
                    )
            if ac:
                print(q, *ac)


if __name__ == "__main__":
    if "pilot" in sys.argv:
        pilot()
    else:
        rows = []
        groups = []
        for n in [90, 180]:
            for q in prompts:
                for a in arms:
                    data = [score_case(a, q, n, i) for i in seeds]
                    rows += data
                    groups.append(sec(q, a, n, data))
        assert len(rows) == 3840 and len(set(z["key"] for z in rows)) == 3840
        csvout("cases.csv", rows)
        csvout("by_prompt.csv", groups)
        print(len(rows), len(groups), "reference", sum(t["same_ref_mm"] != "" for t in rows))
