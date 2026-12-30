"""Replay the complete frozen floor core. Reuse only its 600 matched primary calls.

No changes to floor height, origin, history, or the official scoring protocol.
"""

from common import *
import fcntl
import legacy as lg
from paired import h
from round13.capture import prior_rows
from round7.metrics import evaluate
from round1.codec import sha256
from round9.bridge import fingerprint
from round5.loopback import cases
from score_base import csvout, physical
from collections import Counter


def roster():
    rows = [r for r in prior_rows() if r["group"] != "blind"]
    assert Counter(r["group"] for r in rows) == dict(
        primary=600, swap=600, crossed=256, novel=192, turns=112, stability=256
    )
    histories = cases()[1]
    assert len(histories) == len(lg.origins) == 40
    assert all(np.array_equal(v["hy"], lg.origins[k]["hy"]) for k, v in histories.items())
    primary = {row["case_id"]: row for row in lg.prior}
    last = None
    for row in rows:
        if row["group"] == "primary":
            assert primary[row["item"]["case_id"]] == row["item"]
        if row["turn"] != 1:
            assert last == (row["chain"], row["turn"] - 1)
        last = row["chain"], row["turn"]
    return rows


def files(arm, row):
    if row["group"] == "primary":
        dest = D / "regression" / arm / "motions"
        key = "floor_" + row["item"]["case_id"]
    else:
        dest = D / "floor_core" / arm / "motions"
        key = row["case_id"]
    assert Path(key).name == key and key.isascii()
    return dest / (key + ".npz"), dest / (key + ".json")


def replay(arm, rows):
    root = D / "floor_core" / arm
    store = root / "motions"
    store.mkdir(parents=True, exist_ok=True)
    folder = root / time.strftime("%Y%m%d_%H%M%S")
    folder.mkdir()
    cfg = dict(
        arm=arm,
        model=lg.adapter,
        runner={
            k: h(D / (k + ".py"))
            for k in ["entry", "policy", "transport", "legacy", "floor_core", "score_base"]
        },
    )
    lock = root / "version.json"
    if lock.exists():
        assert json.loads(lock.read_text()) == cfg
    else:
        write(lock, cfg)
    work = [r for r in rows if r["group"] != "primary"]
    assert len(work) == 1416
    prev = None
    with lg.private(arm, folder) as conn:
        for i, row in enumerate(work, 1):
            p = row["prefix"]
            source = lg.origins[p]["hy"] if row["turn"] == 1 else prev
            xfile, jfile = files(arm, row)
            if xfile.is_file() and jfile.is_file():
                rec = json.loads(jfile.read_text())
                assert rec["arm"] == arm and rec["sha256"] == sha256(xfile)
                assert rec["source"] == fingerprint(source)
                with np.load(xfile, allow_pickle=False) as f:
                    prev = f["next_history"].copy()
                assert rec["out"] == fingerprint(prev)
                continue
            payload = dict(prefix=p, text=row["text"], num_frames=row["n"], seed=row["seed"])
            d = lg.request(*conn, payload, {p: {"hy": source}}, lg.role, None, capture=True)
            assert d["text"] == [[row["text"]]]
            m = d["segment_meta"][0]
            assert m["adapter"] == lg.adapter and m["history_origin"] and not m["response_cache"]
            assert m["seed"] == row["seed"] and m["graph_replays"] == m["model_forward_calls"] == 16
            route = lg.labels(row["text"], source, lg.study)
            assert (m["support_from"], m["support_to"], m["transfer"]) == (
                route["state"],
                route["target"],
                route["direction"],
            )
            x, rig, norm, error = lg.from_npy(d, lg.study)
            assert np.array_equal(lg.display, rig)
            before = lg.rebase(source, lg.study, lg.display)[0]
            prev = norm[-20:].copy()
            safe, _, _ = physical(np.concatenate((before, x)), lg.display, m)
            with xfile.open("wb") as handle:
                np.savez(handle, prior=before, motion=x, next_history=prev)
            write(
                jfile,
                dict(
                    arm=arm,
                    source=fingerprint(source),
                    out=fingerprint(prev),
                    sha256=sha256(xfile),
                    motion=hashlib.sha256(d["motion"].tobytes()).hexdigest(),
                    fk_mm=round(error * 1000, 6),
                    **safe
                ),
            )
            if i % 128 == 0:
                print(time.strftime("%T"), arm, i, row["group"], flush=True)
    write(
        folder / "complete.json",
        dict(arm=arm, calls=len(work), version=h(lock), launch=h(folder / "hello.json")),
    )
    print("floor core complete", arm, len(work), flush=True)


def reference():
    root = Path(os.environ["O"]) / "round13_issue10_20261214"
    floor = root / "floor_r13_20261213.json"
    mesh = root / "floor_mesh_r13_20261213.json"
    assert h(floor) == "de5f4b2231ea17decd6830be9365655ef10a9126e0ef501c333ba03e003ef94a"
    assert h(mesh) == "98ff973a2659bc45ba4af6bdfde87b34c48818166fc240677312636023b4a780"
    assert (
        h(mesh.with_suffix(".npz")) == "7d261ce4fba0457de86e500db573d3a19a792bbb2a6f63b617e4f23099c5c232"
    )
    z = json.loads(floor.read_text())
    s = json.loads(mesh.read_text())
    assert len(z["rows"]) == len(s["cases"]) == 2112 and s["vertices"] == [24256, 4598, 2892, 2410]
    return z["rows"], s["cases"]


def audit_arm(arm, rows):
    saved, mesh = reference()
    report = []
    history = None
    for num, row in enumerate(rows, 1):
        cat = row["group"]
        ref = row["case_id"]
        xfile, jfile = files(arm, row)
        rec = json.loads(jfile.read_text())
        assert rec["arm"] == arm and sha256(xfile) == rec["sha256"]
        expected = lg.origins[row["prefix"]]["hy"] if row["turn"] == 1 else history
        assert rec["source"] == fingerprint(expected)
        with np.load(xfile, allow_pickle=False) as f:
            x = np.concatenate((f["prior"], f["motion"]))
            history = f["next_history"].copy()
        assert fingerprint(history) == rec["out"] and x.shape == (20 + row["n"], 201)
        assert np.max(np.abs(x[:20] - lg.rebase(expected, lg.study, lg.display)[0])) < 1.0e-5
        a = evaluate(
            x, row["item"], lg.display, {"crossed": "primary", "stability": "turns"}.get(cat, cat)
        )
        assert a["seam_ok"] == (not rec["seam_fail"])
        if cat == "primary":
            assert int(a["continuous_success"]) == rec["task"]
        old = mesh[ref]
        report.append(
            dict(
                arm=arm,
                idx=num,
                group=cat,
                turn=row["turn"],
                action=row["item"]["action"],
                task=int(a["continuous_success"]),
                reference=int(saved[ref]["after"]["ok"]),
                reference_deep=int(old["body5"] > 0),
                archived_min_cm=round(old["body_m"] * 100, 5),
                fk_mm=rec["fk_mm"],
                motion=rec["motion"],
                **{
                    k: rec[k]
                    for k in (
                        "joint_cm",
                        "root_cm",
                        "seam_deg_s",
                        "seam_fail",
                        "shoulder_deg_s",
                        "shoulder_fail",
                        "deep",
                        "min_cm",
                    )
                }
            )
        )
    return report


def summarize(rows):
    all_rows = []
    summary = []
    for a in arms:
        root = D / "floor_core" / a
        stamps = list(root.glob("*/complete.json"))
        assert len(stamps) == 1
        stamp = json.loads(stamps[0].read_text())
        assert (
            stamp["calls"] == 1416 and stamp["arm"] == a and h(root / "version.json") == stamp["version"]
        )
        assert h(stamps[0].parent / "hello.json") == stamp["launch"]
        measured = audit_arm(a, rows)
        if a == "C":
            control = measured
        for t, u in zip(measured, control):
            assert (t["idx"], t["group"], t["turn"]) == (u["idx"], u["group"], u["turn"])
            t.update(
                same_as_C=int(t["motion"] == u["motion"]),
                gain=int(t["task"] > u["task"]),
                loss=int(t["task"] < u["task"]),
                added=int(t["deep"] > u["deep"]),
                cleared=int(t["deep"] < u["deep"]),
            )
            all_rows.append({k: v for k, v in t.items() if k != "motion"})
        for group in ("all", "primary", "swap", "novel", "crossed", "turns", "stability"):
            z = [t for t in measured if group in ("all", t["group"])]
            rec = dict(
                arm=a,
                group=group,
                n=len(z),
                **{
                    k: sum(r[k] for r in z)
                    for k in (
                        "task",
                        "reference",
                        "reference_deep",
                        "same_as_C",
                        "gain",
                        "loss",
                        "seam_fail",
                        "deep",
                        "shoulder_fail",
                        "added",
                        "cleared",
                    )
                },
                ref_task_disagreements=sum(r["task"] != r["reference"] for r in z),
                ref_deep_disagreements=sum(r["deep"] != r["reference_deep"] for r in z),
                shoulder_peak=max(r["shoulder_deg_s"] for r in z),
                seam_peak=max(r["seam_deg_s"] for r in z),
                min_cm=min(r["min_cm"] for r in z),
                max_delta_cm=round(max(abs(r["min_cm"] - r["archived_min_cm"]) for r in z), 6)
            )
            summary.append(rec)
            if group == "all":
                print(rec)
    assert len(all_rows) == 8064
    csvout("floor_core.csv", all_rows)
    csvout("floor_summary.csv", summary)
    # Internal map for the worker-independent, full-geometry audit.
    mapping = [
        dict(
            arm=t["arm"],
            idx=t["idx"],
            deep=t["deep"],
            min_cm=t["min_cm"],
            path=str(files(t["arm"], rows[t["idx"] - 1])[0].relative_to(D)),
        )
        for t in all_rows
    ]
    write(D / "floor_core" / "surface_inputs.json", mapping)


if __name__ == "__main__":
    rows = roster()
    if sys.argv[1] == "check":
        saved, archive = reference()
        assert len(rows) == 2016
        print(
            len(rows), "core tasks; reference deep", sum(archive[r["case_id"]]["body5"] > 0 for r in rows)
        )
    elif sys.argv[1] == "score":
        summarize(rows)
    else:
        assert sys.argv[1] == "run"
        guard = (D / "run.lock").open("a")
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for arm in sys.argv[2:] or arms:
            assert arm in arms
            replay(arm, rows)
