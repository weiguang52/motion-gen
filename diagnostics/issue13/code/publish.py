"""Generate a self-contained review and a compact export of diagnostics. No raw motions."""

from pathlib import Path
from common import D
import csv, json, hashlib
from pack import pack, get

out = D / "release"
out.mkdir(exist_ok=True)


def csvfile(name, rows, fields):
    with open(out / name, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            if "prefix" in r and r["prefix"].startswith("IH_"):
                r["prefix"] = "floor-A" if "000477" in r["prefix"] else "floor-B"
            w.writerow(r)


clipped = get("cases.csv")
csvfile(
    "cases.csv",
    clipped,
    [
        k
        for k in clipped[0]
        if not k.startswith(("top3_", "raw3_")) and k not in ("prompt", "effective", "sha256")
    ],
)
for f in [
    "evidence.csv",
    "group.csv",
    "probe_cases.csv",
    "probe_group.csv",
    "paired.csv",
    "reproduced.csv",
]:
    if (D / f).exists():
        rows = get(f)
        csvfile(f, rows, [k for k in rows[0] if k != "sha256"])
plan = json.loads((D / "plan.json").read_text())
(out / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n")
tpl = (D / "viewer.in.html").read_text()
assert tpl.count("@@PAYLOAD@@") == 1
for sel in [True, False]:
    target = (out / "review.html") if sel else (D / "review_all.html")
    target.write_text(tpl.replace("@@PAYLOAD@@", pack(sel)), encoding="utf-8")
print("ready", sorted((p.name, p.stat().st_size) for p in out.iterdir()))
