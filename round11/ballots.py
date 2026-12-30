"""Validate a single reviewer's export offline. Withhold attribution until complete."""
import argparse
from collections import Counter
import json
from pathlib import Path

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round5.clean import digest
from .paths import root, code

LEVELS = dict(concepts=["符合", "部分符合", "不符合", "看不清"],
              motion=["自然", "可接受", "明显不自然", "看不清"],
              compare=["A 更好", "B 更好", "接近", "均不合格", "看不清"])
COLUMNS = ("A_meaning", "B_meaning", "A_natural", "B_natural", "preference")


def unique(pairs):
    check(len(pairs) == len(dict(pairs)), "duplicate answer or key")
    return dict(pairs)


def validate(payload, batch, ids):
    check(isinstance(payload, dict) and set(payload) == {"version", "code", "answers", *LEVELS}
          and type(payload["version"]) is int and payload["version"] == 1
          and payload["code"] == batch and all(payload[k] == v for k, v in LEVELS.items()),
          "wrong export or changed scales")
    rows = payload["answers"]
    check(isinstance(rows, dict) and set(rows) <= set(ids), "unknown ballot")
    complete = {}
    for key, row in rows.items():
        check(isinstance(row, dict) and set(row) <= {*COLUMNS, "note"}
              and isinstance(row.get("note", ""), str), "unknown response field")
        for col in set(row) & set(COLUMNS):
            v = row[col]
            check(type(v) is int and 0 <= v <= (4 if col == "preference" else 3), "invalid rating")
        if set(COLUMNS) <= set(row):
            complete[key] = {col: row[col] for col in COLUMNS}
    return complete


def summarize(rows, mapping):
    """Report raw bins. Unclear and both unacceptable remain explicit."""
    check(len(rows) == len(mapping) and set(rows) == set(mapping) and len(rows), "partial review")
    choice = Counter()
    values = {r: {k: [0]*4 for k in ("meaning", "natural")} for r in ("r8","r11")}
    for key, row in rows.items():
        right = mapping[key]["right"]
        check(type(right) is bool, "invalid mapping")
        order = ("r8","r11") if right else ("r11","r8")
        for letter, role in zip("AB", order):
            for k, bins in values[role].items():
                bins[row[letter+"_"+k]] += 1
        choice[(order+("tie", "neither", "unclear"))[row["preference"]]] += 1
    return dict(n=len(rows), counts=values, preference={k: choice[k] for k in
                ("r8","r11","tie","neither","unclear")})


def audit(file, reveal):
    folder = root()/"blind"
    doc = load_json(folder/"manifest.json")
    check(doc["source"] == digest(doc["clips"]) and len(doc["clips"]) == 192
          and sha256(folder/"manifest.json") == load_json(folder/"pages.json")["renderer"],
          "changed blind set")
    ids = {r["key"] for r in doc["clips"]}
    raw = file.read_bytes()
    payload = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)
    scored = validate(payload, doc["source"], ids)
    print("COMPLETE_PAIRS", len(scored), "/", len(ids))
    if not reveal:
        return
    check(set(scored) == ids and len(scored) == 192, "all 192 complete ratings required")
    from .blind import pairing
    from .challenge import frozen
    from .binding import lock
    plan = frozen()
    pairs, commitment = pairing(plan)
    check(lock()["blind_key_commit"] == doc["parent"] == commitment, "changed assignment")
    family = {v["case_id"]: v["action"] for v in plan["rows"]}
    breakdown = {}
    for action in sorted(set(family.values())):
        cell = {k: v for k, v in pairs.items() if family[v["case"]] == action}
        check(len(cell) == 16, "incomplete group")
        breakdown[action] = summarize({k: scored[k] for k in cell}, cell)
    result = dict(overall=summarize(scored, pairs), actions=breakdown,
                  meaning=LEVELS["concepts"], natural=LEVELS["motion"],
                  batch=doc["source"], source=sha256(file), script=code("ballots"))
    check(file.read_bytes() == raw, "ballot changed")
    out = root()/("ratings_"+result["source"][:16]+".json")
    if out.exists():
        check(load_json(out) == result, "different rating summary")
    else:
        write(out, result)
    print("RATINGS", out.name, result["overall"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ballot", type=Path)
    p.add_argument("--reveal", action="store_true", help="Only after all reviewers have finished")
    a = p.parse_args()
    audit(a.ballot, a.reveal)
