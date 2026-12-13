"""Check source, training ledgers, real service exports, mesh captures and static review."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import re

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



def training():
    from .exposure import audit
    from .axes import rebuild
    from .learn import PHASES
    p=root()
    from .dev import real
    from .metrics import stats
    audit(True)
    rebuild(False)
    ref=load_json(p/"pilot_real.json")
    curves=real()
    check(ref["logic"]==sha256(Path(__file__).with_name("metrics.py")) and
          ref["real"]==curves and ref["aggregate"]==stats(list(curves.values())), "source scale")
    src=load_json(p/"donors/manifest.json")
    rows=src["rows"]
    bank=load_json(p/"bank.json")
    check(len(rows)==119 and len({r["group"] for r in rows})==len(rows) and
          src["overlap"]==bank["held_overlap"]==0 and
          sum(r["origin"]=="new" for r in rows)==103 and
          bank["breakdown"]["all"]["groups"]==365, "unfrozen real sources")
    plan=load_json(p/"selection.json")
    check(plan==decide(),"different development selection")
    for seed in SEEDS:
        for stage,(_,_,saves,*_) in PHASES.items():
            d=p/stage/str(seed)
            v=load_json(d/"verified.json")
            init=load_json(d/"settings.json")
            check(init==load_json(d.parent/f"load_{seed}.json") and all(v[k]==x for k,x in init.items()),
                  "different preflight")
            check(v["seed"]==seed and v["steps"]==max(saves) and v["batch"]==44 and
                  v["objective"]=="observed_velocity_mse" and v["fps"]==30 and
                  v["log"]==sha256(d/"updates.jsonl") and v["observed"]==356 and
                  all(sha256(d/(k+".npz"))==h for k,h in v["files"].items()), "snapshot drift")
            print("LEDGER",seed,stage,v["steps"],len(v["files"]),v["observed"],flush=True)
        key=str(seed)
        ref=load_json(p/"bypass"/key/"summary.json")
        check(ref["code"]==plan["code"] and ref["model"]==plan["models"][key] and ref["n"]==160 and len(ref["results"])==160 and
              ref["delta"]==0. and ref["equal"]==160==sum(a["equal"] for a in ref["results"].values()) and
              ref["semantic"]==110==sum(a["success"] for a in ref["results"].values()) and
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
    obs=load_json(p/"observations.json")
    check(obs["source"]==sha256(Path(__file__).with_name("audit.py")) and
          metrics["selection"]==sha256(p/"selection.json"),"assessment changed")
    for role in ROLES:
        curves=load_json(p/"observed"/(role+".json"))
        check(curves["metric"]==sha256(Path(__file__).with_name("metrics.py")) and
              curves["roster"]==digest(suite) and curves["code"]==obs["source"] and
              {k:v["groups"] for k,v in curves["items"].items()}==obs["by_role"][role],"wrist statistics")
        for k,v in curves["items"].items():
            check(v["data"]==sha256(source(role,k)), "different trace source")
        check(load_json(p/"breakdown"/(role+".json"))["code"]==sha256(Path(__file__).with_name("breakdown.py")),
              "scorer drift")
        groups=metrics["roles"][role]
        check(groups==load_json(p/(role+".json")),"changed totals")
        contact=load_json(p/"contact"/(role+".json"))
        check(contact["recipe"]==sha256(Path(__file__).with_name("contacts.py")) and
              contact["witness"]==sha256(Path(__file__).resolve().parents[1]/"round9/witness.py"),"changed triangles")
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
            if role.startswith(("r9_","r10_")):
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
        if role.startswith(("r6_","r8_")):continue
        key=role.split("_")[1]
        series=perf["runs"][key]["stats"][role]
        samples=[]
        for trial,run in (("restart","repeat"),("http" if role.startswith("r10_") else "fresh","first")):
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
    from .onset import records, markers
    data=records()
    expected=[dict({k:v for k,v in r.items() if k not in ("video","reports")},
                 onset=markers(r,data),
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
        if name=="Round10_Quick.html":
            by_key={r["key"]:r for r in rows}
            subset=[by_key[k] for k in meta["preview"]]
            page(path.read_text(encoding="utf-8"),subset,[v for v in index if v["key"] in meta["preview"]])
        else:
            page(path.read_text(encoding="utf-8"),rows,index)
    from .onset import run as onset
    onset(verify=True)
    from .report import run as report
    report(True)
    print("MEDIA",len(rows),meta["images"],flush=True)


def snapshots():
    # Optional probe isolates the final geometric processing in the eager
    # path. It never provides an input to either selection or scoring.
    d=root()/"probe"
    if not d.exists():
        return
    from .onset import records
    from .sources import ninth
    captured=records()
    check({f.name for f in d.glob("*.json")}=={f"{s}.json" for s in SEEDS},
          "missing paired terminal probe")
    for seed in SEEDS:
        doc=load_json(d/f"{seed}.json")
        check(doc["seed"]==seed and doc["code"]==sha256(Path(__file__).with_name("probe.py"))
              and doc["onset"]==sha256(root()/"onset.json")
              and set(doc["roles"])=={f"r{i}_{seed}" for i in (9,10)},"unexpected probe")
        for v,src in ((9,ninth()),(10,root())):
            role=f"r{v}_{seed}"
            entry=doc["roles"][role]
            check(entry["model"]==load_json(src/"selection.json")["models"][str(seed)] and
                  {k:r["display"] for k,r in entry["cases"].items()}==captured[role]["items"],
                  "mismatched optional probe")
    from .probe_report import run as onset_report
    onset_report(verify=True)
    print("PAIRED_PROBE_OK",flush=True)


def files():
    # Per-request arrays are checked above against the response hashes.
    p=root()
    for file in p.rglob("*"):
        rel=file.relative_to(p)
        name=file.name
        if rel.parts[0] in ("tmp","qa") or "motions" in rel.parts:
            continue
        if len(rel.parts)==1:
            if name not in ("bank.json","pilot_real.json","exposure.json","selection.json","locked.sha256",
                    "observations.json","performance.json","comparison.json","report.json",
                    "decision.json","discovery.json","onset.json",
                    "Round10_Quick.html","Round10_Review.html","Round10_Report.html","Round10_Onset.html","Round10_Notes.md","evidence.md",
                    *[v+".json" for v in ROLES]) and not name.startswith(("mesh_safe_","pilot_safe_")):
                continue
        elif rel.parts[0]=="eligible":
            if rel.as_posix() not in ("eligible/inputs.json","eligible/audit.json"):
                continue
        elif rel.parts[0]=="dev":
            if not rel.parts[1].startswith("safe_"):
                continue
        elif rel.parts[0] not in ("window","core","donors","wrists","bypass","http","fresh","restart",
                                   "review","observed","contact","breakdown","probe"):
            continue
        if file.is_file() and file.suffix in (".json",".jsonl",".html",".npz",".npy",".mp4",".bin",".md",".sha256"):
            check(not file.is_symlink() and file.resolve().is_relative_to(p),"out-of-root evidence")
            yield file
    for path in sorted(Path("round10").iterdir()):
        if path.suffix in (".py",".html",".sh"):
            yield path
    yield Path("tests/test_round10.py")
    yield Path("docs/round10.md")


def run(seal=False):
    plan=training()
    endpoints(plan)
    presentation()
    snapshots()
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
