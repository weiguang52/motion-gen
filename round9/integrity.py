"""Check source, training ledgers, real service exports, mesh captures and static review."""
import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from round1.codec import check,sha256
from round3.protocol import load_json
from round5.clean import digest
from round5.loopback import cases
from round7.learn import SEEDS
from .data import root
from .bridge import roster
from .selection import decide
from .measures import ROLES,source,base
from .surface import folder
from .timing import read
from .package import verify as check_clip
from .report import run as report


def training():
    p=root()
    src=load_json(p/"short/manifest.json")
    n=len(src["rows"])
    check(n==18 and src["old_overlap"]==src["held_overlap"]==0 and
          len(set(v["group"] for v in src["rows"]))==n and
          all(sha256(p/"short"/(r["id"]+".npy"))==r["sha256"] for r in src["rows"]),"source identity")
    routes=load_json(p/"windows.json")
    check(routes["digest"]==digest(routes["rows"]) and routes["delta"]==sha256(p/"short/manifest.json"),
          "conditional windows")
    plan=load_json(p/"selection.json")
    check(plan==decide(),"different development selection")
    for seed in SEEDS:
        for stage,steps in [("train",800),("guard",480)]:
            d=p/stage/str(seed)
            v=load_json(d/"verified.json")
            init=load_json(d/"settings.json")
            check(init==load_json(d.parent/f"load_{seed}.json") and all(v[k]==x for k,x in init.items()),
                  "different preflight")
            check(v["seed"]==seed and v["steps"]==steps and v["batch"]==52 and
                  v["log"]==sha256(d/"updates.jsonl") and v["corpus"]["plan"]==sha256(p/"windows.json"),
                  "training evidence")
            with (d/"updates.jsonl").open() as f:
                lines=[json.loads(line) for line in f]
            old=sum(v["corpus"]["old"]["counts"].values())
            seen=Counter()
            check(len(lines)==steps and sum(v["families"].values())==steps*52,"step count")
            for i,m in enumerate(lines,1):
                nums=m["terms"] if stage=="guard" else [m[j] for j in ("loss","prior","whole","cycle","grad")]
                check(i==m["step"] and 0<m["lr"]<=v["lr"] and np.isfinite(nums).all() and
                      min(nums)>=0 and nums[-1]>0 and len(m["ids"])==52 and min(m["ids"])>=0 and
                      max(m["ids"])<old+n,"invalid update")
                seen.update(m["ids"])
            hits=[seen[j] for j in range(old,old+n)]
            check(min(hits)>0 and sum(hits)==v["families"]["short"] and len(seen)==v["observed"],
                  "invalid source counts")
            if stage=="train":
                check(hits==v["short_draws"] and all(sha256(d/(k+".npz"))==h
                      for k,h in v["files"].items()),"unverified snapshots")
            print("LEDGER",seed,stage,len(lines),min(hits),max(hits),sum(hits),flush=True)
        key=str(seed)
        ref=load_json(p/"bypass"/key/"summary.json")
        check(ref["model"]==plan["models"][key] and ref["n"]==160 and len(ref["results"])==160 and
              ref["equal"]==sum(a["equal"] for a in ref["results"].values()) and
              ref["semantic"]==sum(a["success"] for a in ref["results"].values()) and
              all(sha256(p/"bypass"/key/name)==h for name,h in ref["hashes"].items()),"invalid bypass")
    return plan


def endpoints(plan):
    p=root()
    suite=roster()
    timing=cases()[0]
    perf=load_json(p/"performance.json")
    metrics=load_json(p/"comparison.json")
    check(metrics["code"]==sha256(Path(__file__).with_name("measures.py")) and
          perf["code"]==sha256(Path(__file__).with_name("timing.py")),"scorer drift")
    for role in ROLES:
        groups=metrics["roles"][role]
        check(groups==load_json(p/(role+".json")),"changed totals")
        contact=load_json(p/"contact"/(role+".json"))
        check(contact["recipe"]==sha256(Path(__file__).with_name("contacts.py")) and
              contact["witness"]==sha256(Path(__file__).with_name("witness.py")),"changed triangles")
        count=0
        for tag,rows in suite.items():
            path=source(role,tag)
            derived=groups["groups"][tag]
            check(sha256(path)==derived["sha256"] and digest(rows)==plan["roster"][tag],"different tasks")
            data=load_json(path)
            files=data["sha256"] if "sha256" in data else data["hashes"]
            directory=folder(role,tag)/"motions"
            ids={r["case_id"] for r in rows}
            check(len(rows)==len(ids) and ids==set(files)=={f.stem for f in directory.glob("*.npz")},
                  "unpaired response")
            for key,h in files.items():
                check(sha256(directory/(key+".npz"))==h,"damaged motion")
            for view in ("normalized","native"):
                values=data["scores"][view]
                check(set(values)==ids and
                      sum(int(v["continuous_success"]) for v in values.values())==derived[view]["passed"] and
                      sum(int(v["seam_ok"]) for v in values.values())==derived[view]["seams"],"totals mismatch")
            if "mesh" in derived:
                m=base(role)/"surface"
                skin=load_json(m/(tag+".json"))
                check(skin["sha256"]==sha256(m/(tag+".npz")) and skin["stats"]["all"]==derived["mesh"]
                      and skin["source"]==derived["sha256"],"changed display mesh")
            if role.startswith("r9_"):
                check(data["variant"]==role and data["eval_set"]==plan["roster"][tag] and
                      data["fk_max_mm"]<.1 and "mesh" in derived,"invalid transport")
                if tag in ("turns","stability"):
                    last={}
                    for r in rows:
                        entry=data["mesh"][r["case_id"]]
                        if r["turn"]>1:
                            prior=last[r["chain"]]
                            check(entry["previous"]==prior and entry["input_hash"]==data["mesh"][prior]["tail_hash"],
                                  "broken continuation")
                        last[r["chain"]]=r["case_id"]
            count+=len(files)
        check(count==2016,"missing replies")
        print("RECHECK",role,count,flush=True)
        if role.startswith("r6_"):continue
        key=role.split("_")[1]
        series=perf["runs"][key]["stats"][role]
        samples=[]
        for trial,run in (("restart","repeat"),("http" if role.startswith("r9_") else "fresh","first")):
            t,hashes,weight,summary=read(role,trial,timing)
            samples.append(hashes)
            check(t.shape==(80,2) and weight==series["model"] and series[run]==summary["stats"],"timing identity")
        check(series["hash_matches"]==sum(u==v for u,v in zip(*samples)),"replay identity")


def page(text,rows,index):
    frames=dict(re.findall(r'<script id="frames-([0-9_a-z]+)" type="application/octet-stream">([^<]*)</script>',text))
    check(rows and len(rows)==len(frames),"wrong clip count")
    for r in rows:
        payload=base64.b64decode(frames[r["key"]],validate=True)
        check(hashlib.sha256(payload).hexdigest()==r["projection"]["sha256"],"wrong offline track")
    details=dict(re.findall(r'<script id="close-([0-9_a-z]+)" type="application/json">([^<]*)</script>',text))
    check(len(details)==len(index),"wrong zoom count")
    for v in index:
        doc=load_json(root()/"review/closeups"/v["file"])
        check(json.loads(details[v["key"]])==doc,"edited image")
    embedded=re.search(r'<script id="metaData" type="application/json">([^<]*)</script>',text)
    expected=[dict({k:v for k,v in r.items() if k not in ("video","reports")},
                 reports=[{k:v for k,v in report.items() if k!="hashes"} for report in r["reports"]]) for r in rows]
    check(embedded and json.loads(embedded.group(1))==expected,"changed clip labels")


def presentation():
    d=root()/"review"
    meta=load_json(d/"package.json")
    archive=load_json(d/"manifest.json")
    rows=archive["clips"]
    check(meta["n"]==len(rows) and archive["plan"]==sha256(d/"plan.json") and
          meta["index"]==sha256(d/"closeups/index.json") and
          meta["template"]==sha256(Path(__file__).with_name("review.html")),"changed presentation")
    for r in rows:
        check_clip(d,r)
        for v in r["reports"]:
            for k,h in zip(r["ids"],v["hashes"],strict=True):
                check(sha256(folder(v["role"],r["tag"])/"motions"/(k+".npz"))==h,"wrong film source")
    index=load_json(d/"closeups/index.json")["items"]
    for name,h in meta["pages"].items():
        path=root()/name
        check(sha256(path)==h,"changed review file")
        page(path.read_text(encoding="utf-8"),rows,index)
    report(True)
    print("MEDIA",len(rows),meta["images"],flush=True)


def files():
    # Exclude disposable compiler/browser caches. Individual motion hashes are
    # verified by endpoints() via each pinned response registry.
    p=root()
    for file in p.rglob("*"):
        rel=file.relative_to(p)
        if rel.parts[0] in ("tmp","qa") or "motions" in rel.parts:continue
        if len(rel.parts)==1:
            if file.name not in ("windows.json","crop_audit.json","selection.json","locked.sha256",
                    "decision.json","performance.json","comparison.json","report.json","evidence.md",
                    "Round9_Review.html","Round9_Report.html","full_mid.json","full_s800.json",
                    "full_guard.json",*[v+".json" for v in ROLES]):continue
        elif rel.parts[0] not in ("train","guard","mid","short","joint","bypass","http","fresh",
                                  "restart","review","terminal","contact","breakdown"):continue
        if file.is_file() and file.suffix in (".json",".jsonl",".html",".npz",".npy",".mp4",".bin",".md",".sha256"):
            check(not file.is_symlink() and file.resolve().is_relative_to(p),"out-of-root evidence")
            yield file
    for path in sorted(Path("round9").iterdir()):
        if path.suffix in (".py",".html",".sh"):yield path
    yield Path("tests/test_round9.py")


def run(seal=False):
    plan=training()
    endpoints(plan)
    presentation()
    paths=sorted(set(files()),key=str)
    record=root()/"release.sha256"
    body="".join(sha256(f)+"  "+str(f)+"\n" for f in paths)
    if seal:
        with record.open("x",encoding="utf-8") as out:out.write(body)
    check(record.read_text(encoding="utf-8")==body,"release mismatch")
    print("VERIFIED_RELEASE",len(paths),sha256(record),flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser()
    mode=a.add_mutually_exclusive_group()
    mode.add_argument("--seal",action="store_true")
    mode.add_argument("--training",action="store_true")
    mode.add_argument("--exports",action="store_true")
    args=a.parse_args()
    if args.training:training()
    elif args.exports:endpoints(load_json(root()/"selection.json"))
    else:run(args.seal)
