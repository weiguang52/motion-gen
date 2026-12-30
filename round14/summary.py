"""Compact, reproducible per-response ledger with separate semantic and contact columns."""
import csv
import io

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json
from round5.clean import digest
from round12.plan import CN
from .freeze import select
from .replay import load, ROLES, verified


def rows(cases, plan, role):
    by_key = {i["id"]: (c, i) for c in cases.values() for i in c["items"]}
    check(len(by_key) == len(plan["rows"]) == 80, "incomplete table")
    for r in plan["rows"]:
        c, i = by_key[r["case_id"]]
        m = i["contact"]
        yield dict(role=role, sequence=c["chain"], input=c["prefix"], stage=r["phase"],
                   turn=r["turn"], duration_s=r["n"]//30, seed=r["seed"], cn=CN[r["action"]],
                   text=r["text"], seam=not i["warning"]["seam"], joint_cm=100*i["joint_m"],
                   pelvis_cm=100*i["root_m"], max_shoulder_dps=i["peak_seam_dps"],
                   min_hand_cm=100*m["hands_m"], min_foot_cm=100*m["feet_m"],
                   hip_near_frames=m["near"], roll_bias_deg=i["roll_med"], peak_roll_deg=i["roll_peak"],
                   pitch_peak_deg=i["pitch_peak"], tail_peak_deg=i["tail_peak"],
                   structure=i["structure"], action=i["task"], unilateral_detail=i["detail"],
                   chain_ok=c["task"], chain_geometry=c["technical"], two_hip_checks=c["grounded"],
                   request_ms=i["ms"])


def report(data):
    def num(field, pct=100, standing=False):
        values = [x[field] for x in data if not standing or x["stage"] in ("single", "multi")]
        return round(float(np.percentile(values, pct)), 4)

    print("STAGES", len(data), "SEAMS", sum(i["seam"] for i in data),
          "MAX_JOINT_CM", num("joint_cm"), "MAX_ROOT_CM", num("pelvis_cm"),
          "PEAK_DPS", num("max_shoulder_dps"), "HAND/FOOT_CM", num("min_hand_cm", 0),
          num("min_foot_cm", 0), "STAND_P95", num("roll_bias_deg", 95, True),
          num("peak_roll_deg", 95, True), num("pitch_peak_deg", 95, True))
    for phase in ("single", "multi", "down"):
        first = [x for x in data if x["stage"] == phase and x["turn"] == 1]
        print(phase, "n", len(first), "technical", sum(x["chain_geometry"] for x in first),
              "passed", sum(x["chain_ok"] is True for x in first),
              "known", sum(x["chain_ok"] is not None for x in first),
              "near_and_ok", sum(x["two_hip_checks"] is True and x["chain_ok"]
                                 and x["chain_geometry"] for x in first))


def main():
    p, plan, inputs = load()
    count, pool = select()
    check(dict(count) == plan["count"] and sorted(pool) == plan["qualified"], "selection drift")
    for k, record in plan["inputs"].items():
        h, info = pool[record["key"]]
        check(info == record and np.array_equal(inputs[k], h), "different origin")
    data = []
    for role in ROLES:
        d, _ = verified(role, plan)
        obj = load_json(d/"scores.json")
        check(obj["source"] == sha256(d/"responses.json") and obj["design"] == digest(plan),
              "different audit")
        values = list(rows(obj["chains"], plan, role))
        print(role)
        report(values)
        data.extend(values)
    dest = p/"round14_cases.csv"
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)
    content = out.getvalue().encode("utf-8-sig")
    if not dest.exists():
        with dest.open("xb") as f:
            f.write(content)
    check(dest.read_bytes() == content, "changed ledger")
    print(dest.name, len(data), sha256(dest))


if __name__ == "__main__":
    main()
