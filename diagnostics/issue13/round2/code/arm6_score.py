"""Report frozen and new draws separately. The base four-way report is not rewritten."""

import csv
import gzip
import base64
import subprocess
from collections import Counter
from common import *
from paired import read, h
from quality import auxiliary, load_one, csvout, geodesic
from arm6_run import FRESH, TARGETS, EXTRA
from pack import shape

ALL = ("C", "R", "T", "T6", "RT", "RT6")
HARD = ("seam_fail", "deep", "shoulder_fail")


def raw_scores():
    from audit import score_case

    cfg = json.loads((D / "plan.json").read_text())
    lock = json.loads((D / "lock.json").read_text())
    assert lock["sha"] == h(D / "plan.json") and all(v == h(D / k) for k, v in lock["files"].items())
    rows = []
    for s, tests in [(cfg["seeds"], cfg["prompts"]), (cfg["extra_seeds"], cfg["extra_prompts"])]:
        for q in tests:
            for n in (90, 180):
                for a in cfg["arms"]:
                    for seed in s:
                        out = score_case(a, q, n, seed)
                        assert out["release"] == int("T" in a)
                        rows.append(out)
    assert len(list((D / "raw").glob("*.npy"))) == len(rows)
    csvout("signals.csv", rows)
    print(D.name, "independently checked", len(rows))


def groups():
    for root in ("matched", "control", "fresh"):
        p = D / "arm6" / root
        subprocess.run(
            [sys.executable, "-B", __file__, "score"], env=dict(os.environ, D=str(p)), check=True
        )
    primary = read("cases.csv") + read("confirm_cases.csv")
    old_keys = {t["key"] for t in primary if int(t["release"])}
    assert {t["key"] for t in read(D / "arm6/matched/signals.csv")} == old_keys and len(old_keys) == 560
    data = {}

    def ingest(path, rows, adjusted):
        for t in rows:
            q, n, s = t["q"], int(t["frames"]), int(t["seed"])
            if s in FRESH:
                c = "fresh"
            elif s in seeds:
                c = "main"
            else:
                assert s in holdout
                c = "confirm"
            if q not in (EXTRA if c == "confirm" else TARGETS):
                continue
            a = t["arm"] + ("6" if adjusted else "")
            key = c, q, n, s
            assert a not in data.setdefault(key, {})
            data[key][a] = (path, t)

    ingest(D, primary, False)
    for g in ("matched", "control", "fresh"):
        path = D / "arm6" / g
        ingest(path, read(path / "signals.csv"), g != "control")
    assert len(data) == 440 and all(set(cell) == set(ALL) for cell in data.values())
    return data


def measure(key, cell):
    c, q, n, seed = key
    path0 = cell["C"][1]["prefix"]
    assert all(r["prefix"] == path0 for p, r in cell.values())
    motions = {k: load_one(p, t) for k, (p, t) in cell.items()}
    signals = {}
    for arm, (folder, r) in cell.items():
        d = motions[arm]
        val = auxiliary(d)
        local = d["local_rot_mats"][0].astype(float)
        speed = geodesic(local[1:, 16:22], local[:-1, 16:22]) * 30
        frame, joint = np.unravel_index(speed[:, 2:].argmax(), speed[:, 2:].shape)
        extra = arm.endswith("6")
        reference = arm.rstrip("6")
        ref = cell[reference][1]
        if extra:
            for k in ("axis", "release", "key_id", "redirect", "prior_top", "prefix", "seed"):
                assert r[k] == ref[k]
            assert abs(float(r["trust"]) - float(ref["trust"])) < 1.0e-5
        b = motions[reference]
        base = b["local_rot_mats"][0]
        untouched = max(
            abs(base[:, :16] - local[:, :16]).max(),
            abs(base[:18] - local[:18]).max(),
            abs(base[-1] - local[-1]).max(),
            abs(d["global_orient"] - b["global_orient"]).max(),
        )
        drift = 1000 * float(np.max(np.linalg.norm(d["transl"] - b["transl"], axis=-1)))
        assert untouched < 1.0e-4
        item = dict(
            cohort=c,
            q=q,
            seconds=n // 30,
            seed=seed,
            arm=arm,
            **{
                k: int(r[k])
                for k in (
                    "wave",
                    "lower",
                    "both",
                    "success",
                    "sustain",
                    "strict",
                    "side_hold",
                    "retained",
                    "opp_wave",
                    "release",
                    "front_low",
                    "legs",
                    *HARD,
                )
            },
            shoulder_deg_s=float(r["shoulder_deg_s"]),
            elbow=val["elbow"],
            wrist=val["wrist"],
            peak_wrist_cm=val["peak_wrist_cm"],
            peak_frame=int(frame + 1),
            peak_joint=int(joint + 18),
            before18=round(float(speed[:17, 2:].max()), 3),
            after18=round(float(speed[17:, 2:].max()), 3),
            max_preserved_error=round(float(untouched), 8),
            root_delta_mm=round(drift, 6),
            end_cm=float(r["end_cm"]),
            mesh_cm=float(r["min_cm"]),
            seam_deg_s=float(r["seam_deg_s"])
        )
        signals[arm] = item
    return signals, motions


def changed(record):
    a, b = record
    keys = ("success", "front_low") if a["q"] in ("DR", "DL") else ("both", "strict", "success")
    return any(a[k] != b[k] for k in keys)


def summarize(all_rows):
    summary = []
    for cohort in ("main", "confirm", "fresh"):
        for group, qs in [
            ("all", TARGETS),
            ("end", TARGETS[:4]),
            ("floor", TARGETS[4:6]),
            ("front", TARGETS[6:]),
        ]:
            for s in (0, 3, 6):
                for arm in ALL:
                    z = [
                        r
                        for r in all_rows
                        if r["arm"] == arm
                        and r["cohort"] == cohort
                        and s in (0, r["seconds"])
                        and r["q"] in qs
                    ]
                    if not z:
                        continue

                    def total(k):
                        return sum(r[k] for r in z)

                    def peak(k):
                        return max(r[k] for r in z)

                    summary.append(
                        dict(
                            cohort=cohort,
                            group=group,
                            seconds=s,
                            arm=arm,
                            n=len(z),
                            **{
                                k: total(k)
                                for k in (
                                    "success",
                                    "both",
                                    "strict",
                                    "wave",
                                    "lower",
                                    "retained",
                                    "front_low",
                                    "side_hold",
                                    *HARD,
                                )
                            },
                            elbow_over=sum(r["elbow"] > 1000 for r in z),
                            wrist_over=sum(r["wrist"] > 1000 for r in z),
                            either_over=sum(max(r["wrist"], r["elbow"]) > 1000 for r in z),
                            before18_over=sum(r["before18"] > 1000 for r in z),
                            after18_over=sum(r["after18"] > 1000 for r in z),
                            max_shoulder=peak("shoulder_deg_s"),
                            max_elbow=peak("elbow"),
                            max_wrist=peak("wrist"),
                            cm_p95=round(float(np.percentile([r["peak_wrist_cm"] for r in z], 95)), 3),
                            cm_max=peak("peak_wrist_cm"),
                            max_preserved_error=peak("max_preserved_error"),
                            max_root_mm=peak("root_delta_mm")
                        )
                    )
    csvout("arm6_summary.csv", summary)
    for r in summary:
        if r["seconds"] == 0 and r["arm"] in ("RT", "RT6") and r["group"] in ("all", "end"):
            print(
                *(
                    r[k]
                    for k in (
                        "cohort",
                        "arm",
                        "group",
                        "n",
                        "success",
                        "strict",
                        "either_over",
                        "before18_over",
                        "after18_over",
                        "max_elbow",
                        "max_wrist",
                        "cm_max",
                        "seam_fail",
                        "deep",
                        "shoulder_fail",
                    )
                )
            )


def render(items):
    view = (D / "viewer.in.html").read_text()
    style = view.split("<style>")[1].split("</style>")[0]
    controls = view.split('<section class="bar controls">')[1].split("</section>")[0]
    drawing = "function skel(" + view.split("function skel(")[1].split("function row(")[0]
    raw = json.dumps(
        sorted(items, key=lambda x: -x["severity"]), separators=(",", ":"), allow_nan=False
    ).encode()
    enc = base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode()
    html = (D / "arms.in.html").read_text()
    for k, payload in {"STYLE": style, "DRAW": drawing, "CONTROLS": controls, "PAYLOAD": enc}.items():
        assert html.count("@@" + k + "@@") == 1
        html = html.replace("@@" + k + "@@", payload)
    (D / "arms.html").write_text(html.rstrip() + "\n")
    (D / "arms.b64").write_text(enc)
    print("All flagged pairs for manual inspection", len(items))


def compare():
    records = []
    items = []
    for key, cell in groups().items():
        cohort, q, n, s = key
        signals, d = measure(key, cell)
        records.extend(signals.values())
        for base in ("T", "RT"):
            guard = base + "6"
            pair = [signals[base], signals[guard]]
            severity = max(max(x["elbow"], x["wrist"]) for x in pair)
            if severity <= 1000 and not changed(pair):
                continue
            items.append(
                dict(
                    cohort=cohort,
                    q=q,
                    text=prompts[q],
                    n=n,
                    seed=s,
                    severity=severity,
                    difference=changed(pair),
                    rows=pair,
                    points=[shape(d[a], n)[0] for a in (base, guard)],
                )
            )
    assert len(records) == 2640
    csvout("arm6_trials.csv", records)
    summarize(records)
    render(items)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "score":
        raw_scores()
    else:
        compare()
