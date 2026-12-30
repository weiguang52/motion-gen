"""Combine independent closure, physical safety and baseline controls for the exact same cases."""
import argparse
import csv
import io

from round1.codec import check, sha256
from round3.protocol import load_json
from round12.ledger import row_data, join, overview_role, paired
from round12.plan import load
from .audit import verified
from .paths import root, code, record, ROLES, prior, PARENT_RELEASE


def compile_role(role, cases):
    from .tracks import series
    folder = root()
    p = folder/("scores_"+role+".json")
    mask = folder/("mesh_"+role+".json")
    media = folder/"tracks"/role/"index.json"
    out, _ = verified(role)
    scores, surface, tracks = [load_json(f) for f in (p, mask, media)]
    check(scores["source"] == sha256(out/"complete.json") and scores["role"] == role and
          scores["methods"] == code("audit") and
          surface["source"] == tracks["response"] == sha256(out/"responses.json") and
          surface["sha"] == sha256(mask.with_suffix(".npz")) and
          surface["methods"] == code("surface", "body") and
          tracks["method"] == code("tracks") and tracks["scores"] == sha256(p),
          "audit identity mismatch")
    stages, chains = {}, {}
    for key, rows in series(cases).items():
        items = []
        for r in rows:
            cid = r["case_id"]
            item = row_data(r, scores["rows"][cid], surface["cases"][cid], tracks["cases"][cid])
            stages[cid] = item
            items.append(item)
        chains[key] = join(items, scores["turns"][key])
    check(len(stages) == 1856 and len(chains) == 1088, "unexpected denominators")
    return dict(rows=stages, chains=chains, timing=scores["time"], role=role,
                identity=[sha256(f) for f in (p, mask, media)])


def sheet(roles, plan, verify):
    buf = io.StringIO(newline="")
    prompts = {r["case_id"]:r["text"] for r in plan["rows"]}
    writer = None
    for role,d in roles.items():
        for k,r in d["rows"].items():
            row = dict(role=role, english=prompts[k])
            row.update({x:y for x,y in r.items() if x not in ("warning","contact")})
            row.update({"risk_"+x:y for x,y in r["warning"].items()})
            row.update({"mesh_"+x:y for x,y in r["contact"].items()})
            if not writer:
                writer = csv.DictWriter(buf, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    f = root()/"cases.csv"
    data = buf.getvalue().encode("utf-8-sig")
    if not verify:
        with f.open("xb") as fp:
            fp.write(data)
    check(f.read_bytes() == data, "spreadsheet drift")
    return sha256(f)



def compare(test, control):
    results = paired(test, control)
    for cell in results.values():
        cell["new"] = cell.pop("r11")
        cell["prior"] = cell.pop("r6")
    return results


def run(verify=False):
    plan = load()
    old = load_json(prior()/"summary.json")
    ledger = prior()/"ledger.json"
    check(sha256(prior()/"release.sha256")==PARENT_RELEASE and old["records"]==sha256(ledger)
          and old["plan"]==plan["sha256"], "unmatched parent")
    roles = load_json(ledger)
    check(len(roles)==4, "missing control arm")
    restart = load_json(root()/"restart.json")
    differences = {}
    for role in ROLES:
        roles[role] = new = compile_role(role, plan["rows"])
        check(restart[role]["before"]==new["timing"], "different measurement")
        differences[role] = {k: compare(new, roles[role.replace("r13",k)]) for k in ("r11","r6")}
    overview_data = {k:overview_role(d) for k,d in roles.items()}
    for role in old["roles"]:
        check(overview_data[role]==old["roles"][role], "scorer drift")
    detail = root()/"ledger.json"
    record(detail, roles, verify)
    output = dict(plan=plan["sha256"], records=sha256(detail), sheet=sheet(roles, plan, verify),
                  roles=overview_data, timing={k:v["timing"] for k,v in roles.items()}, restart=restart,
                  method=code("ledger"), paired=differences)
    record(root()/"summary.json", output, verify)
    for k,s in overview_data.items():
        print("SUMMARY", k, s["single"]["task"], s["chains"]["multi"]["task"],
              s["down"]["task"], s["chains"]["cycle"]["task"],
              s["chains"]["cycle"]["clean"], s["all"]["warning"])
    print("LEDGER_OK", output["records"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
