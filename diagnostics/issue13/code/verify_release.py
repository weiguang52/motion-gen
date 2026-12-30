"""Validate public tables + all embedded P4/P5 motions with the standard library only."""

from pathlib import Path
from itertools import product
import sys, csv, json, base64, gzip, re, math, struct


def verify(root):
    def table(f):
        with open(root / f, encoding="utf-8-sig") as fp:
            return list(csv.DictReader(fp))

    def unique(seq):
        index = {r["case"]: r for r in seq}
        assert len(index) == len(seq)
        return index

    plan = json.loads((root / "plan.json").read_text())
    seeds = plan["old"] + plan["new"]
    assert len(set(seeds)) == 10
    rows = unique(table("cases.csv"))
    assert set(rows) == {
        f"{k}_{q}_{n}_{s}"
        for k, q, n, s in product(plan["arms"], plan["prompts"], plan["frames"], seeds)
    }
    assert len(rows) == 2000
    for r in rows.values():
        a = r["arm"]
        n = int(r["frames"])
        assert (int(r["legs"]) >= 3) == bool(int(r["wave"]))
        assert int(r["both"]) == int(r["wave"]) * int(r["lower"])
        if a == "A":
            continue
        assert r["intent"] == "1" and r["horizon"] == "18"
        for side in ("R", "L"):
            c = float(r["trust"]) * float(r["parts_" + side]) * plan["arms"][a]
            assert abs(float(r["w_" + side]) - 0.97 * c) < 1e-5
            assert abs(float(r["dc_" + side]) - (0.65 if n == 90 else 0) * c) < 1e-5
    mech = unique(table("probe_cases.csv"))
    assert len(mech) == 520
    for q, s, n in product(["P4", "P5", "L4", "L5"], seeds, plan["frames"]):
        tail = f"_{q}_{n}_{s}"
        for mode in ["Ref", "V0", "Cos", "Z", "Drop1", "No18"] + (["NoDC"] if n == 90 else []):
            r = mech[mode + tail]
            if mode == "Ref":
                assert float(r["reference_error_mm"]) < 0.1
                for k in ["legs", "wave", "lower", "both", "side_hold"]:
                    assert r[k] == rows["C" + tail][k]
            if mode == "NoDC":
                assert float(r["dc_R"]) == float(r["dc_L"]) == 0
            if mode == "V0":
                assert float(r["w_R"]) == float(r["w_L"]) == 0
    assert len(table("evidence.csv")) == 160
    for group, data, total in [("group.csv", rows, 600), ("probe_group.csv", mech, 156)]:
        report = table(group)
        assert len(report) == total
        for r in report:
            rr = [
                i
                for i in data.values()
                if all(i[k] == r[k] for k in ("q", "arm", "frames"))
                and r["split"] in ("all", i["split"])
            ]
            assert len(rr) == int(r["total"]) == (10 if r["split"] == "all" else 5)
            for k in (
                "wave",
                "lower",
                "both",
                "side_hold",
                "sustain",
                "wrong_only",
                "opp_wave",
                "pose_all",
            ):
                assert sum(int(i[k]) for i in rr) == int(r[k])
    for r in table("paired.csv"):
        assert int(r["alt"]) - int(r["C"]) == int(r["wins"]) - int(r["losses"])
        assert sum(int(r[k]) for k in ["wins", "losses", "tied"]) == int(r["total"])
    if (root / "reproduced.csv").exists():
        eq = table("reproduced.csv")
        assert len(eq) == 50 and all(
            float(i["max_err_mm"]) < 0.1 and i["same_lower"] == i["same_wave"] == "1" for i in eq
        )
    html = (root / "review.html").read_text(encoding="utf8")
    encoded = re.search('id="payload">([A-Za-z0-9+/=]+)</script>', html).group(1)
    report = json.loads(gzip.decompress(base64.b64decode(encoded, validate=True)))
    assert report["num"] == 200 and set(report["x"]) == {
        k for k, r in rows.items() if r["q"] in ("P4", "P5")
    }
    for key, a in report["x"].items():
        r = rows[key]
        n = int(r["frames"])
        buf = base64.b64decode(a[0], validate=True)
        assert len(buf) == 132 * n
        assert a[1:] == [
            float(r[k])
            for k in [
                "legs",
                "end_cm",
                "width_cm",
                "side_hold",
                "opp_wave",
                "late_legs",
                "pose_frac",
                "wave",
                "lower",
                "both",
                "sustain",
            ]
        ]
        for j in range(66):
            pos = 0
            for v in struct.unpack_from("<" + str(n) + "h", buf, j * 2 * n):
                pos += v
                assert abs(pos) < 5000
    print("PASS: 2000 main + 520 probes, paired tables, 200 playable skeleton streams")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent)
