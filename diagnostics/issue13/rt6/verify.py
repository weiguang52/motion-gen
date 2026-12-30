"""CPU-only audit of the RT6 evidence. Python 3.10+, no models or pickle files."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
R2 = HERE.parent / "round2"
VARIANTS = ("C", "RT", "RT6")
JOINTS = ("shoulder", "elbow", "wrist")
SIZES = {"standing":1856, "natural":80, "floor":2016}
RUNTIME = "77587c022f890a3a09842f57ee8f87673dcf90be17d570a8b6842f29ebf59c42"
PARENT = "53e62450eeee3c13177c06f889263e0b210376d3445fe2600eff699ea6dbda0c"

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def load(f):
    return json.loads(f.read_text(encoding="utf-8"))

def records(f):
    reader = gzip.open if f.name.endswith(".gz") else open
    with reader(f, "rt", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))

def check(expr, msg):
    if not expr:
        raise ValueError(msg)

def check_profile(root):
    import ast
    info=load(HERE/"selection.json")
    ref=load(R2/"provenance.json")
    reviewed=load(R2/"arm6_plan.json")["matched"]
    check(info["candidate"]=="RT6" and info["deploy"] is False and info["training_steps"]==0,"selection")
    check(info["variant"]==ref["variant"] and info["adapter_sha256"]==ref["adapter"]
          and info["checkpoint_sha256"]==ref["checkpoint"], "model")
    check(info["design"]["slots"]==ref["slots"]==200 and info["design"]["steps"]==ref["launches"]==16,
          "compute")
    check(info["materialization"]=="check/arm6/matched" and info["entry_env"]==
          dict(WAVE_TEST_MODE="RT",ISSUE13_TRANSPORT="1",R8_FUSE="0"),"candidate activation")
    p=R2/"code"
    base=(p/"transport.py").read_text(encoding="utf-8")
    expected=info["runtime"]
    check(sha(p/"transport.py")==PARENT and expected["transport.py"]==RUNTIME,"variant")
    check(sha(p/"arm6_run.py")==reviewed["configuration"]["source_sha256"]==expected["arm6_run.py"],
          "reviewed materializer")
    consts={}
    for item in ast.parse((p/"arm6_run.py").read_text(encoding="utf-8")).body:
        if isinstance(item,ast.Assign) and isinstance(item.targets[0],ast.Name):
            name=item.targets[0].id
            if name in ("OLD","NEW"):
                consts[name]=ast.literal_eval(item.value)
    check(base.count(consts["OLD"])==1, "unexpected shoulder implementation")
    proposed=base.replace(consts["OLD"],consts["NEW"])
    check(hashlib.sha256(proposed.encode()).hexdigest()==RUNTIME==reviewed["code"]["transport.py"],
          "reviewed transport")
    for script in ("entry.py","policy.py"):
        check(sha(p/script)==expected[script]==reviewed["code"][script],"reviewed entry")
    check(reviewed["configuration"]["thresholds_deg_per_frame"]==[info["budget_deg_per_frame"][j]
          for j in JOINTS],"per-frame budget")
    print("RT6 selector matches the reviewed arm6 implementation")

def check_heads(root):
    f = root/"no_history.csv"
    table = records(f)
    s = load(root/"no_history.json")
    check(s["sha256"] == sha(f), "unpaired no-prefix manifest")
    check(len(table)==s["equal"]==s["equal_r13"]==s["n"]==160, "missing no-prefix data")
    check(s["delta"]==s["flips"]==0 and s["semantic"]==110, "no-prefix changes")
    provenance=load(R2/"provenance.json")
    check(s["model"]==provenance["adapter"] and s["checkpoint"]==provenance["checkpoint"],"no-prefix model")
    check(Counter(int(r["pack"]) for r in table)==Counter({i:10 for i in range(60,76)}), "batch order")
    check(len({r["idx"] for r in table})==160 and sum(int(r["task"]) for r in table)==110,"no-prefix scoring")
    check([int(r["idx"]) for r in table]==list(range(1,161)), "no-prefix row order")
    for r in table:
        check(r["output_sha256"]==r["stock_sha256"]==r["r13_sha256"], "no-prefix hash mismatch")
        check(r["task"]==r["original_task"] and float(r["max_abs"])==0 and
              r["equals_stock"]==r["equals_r13"]=="1", "no-prefix regression")
    decoded=records(root/"decoded.csv")
    check(len(decoded)==160,"incomplete native decode")
    spikes=[]
    for r,s in zip(table,decoded):
        check(all(r[k]==s[k] for k in ("idx","frames","seed")) and r["output_sha256"]==s["raw_sha256"],
              "decoded pairing")
        check(s["device"]=="cuda" and not int(s["over_steps"]) and all(float(s[k])<=1000 for k in JOINTS),
              "native decoder speed")
        check(0<int(s["out_frame"])<int(s["frames"]) and 16<=int(s["peak_joint"])<22, "peak indices")
        check(float(r["shoulder_peak"])<=1000 and float(r["elbow_peak"])<=1000,"raw shoulder/elbow spikes")
        if float(r["wrist_peak"])>1000:
            spikes.append((int(r["idx"]),int(r["seed"])))
    check(spikes==[(18,83),(19,127)],"raw no-prefix peaks")
    print("no prefix: 160/160 exactly match Lite and R13 A, 110/160 tasks, 2 raw vs 0 exported wrist flags")

def check_histories(root):
    allrows = records(root/"histories.csv.gz")
    data = {(r["variant"],r["family"],int(r["idx"])):r for r in allrows}
    check(len(data)==len(allrows)==3952*3,"history count/uniqueness")
    check(sha(R2/"history.csv.gz")=="e3cfe069f4ba7b9010e7e070a7d8578f9a31ff8e9d10ac7baa87d51f2e12c28d","prior histories")
    check(sha(R2/"floor_core.csv.gz")=="c16c952df503f10cd8d39c0f730f1b962c571ecfe18bbd24571699c855c87f07","prior floor")
    prior = {}
    for filename in ("history.csv.gz","floor_core.csv.gz"):
        for r in records(R2/filename):
            if r["arm"] not in ("C","RT"):
                continue
            family = "floor" if filename.startswith("floor") else r["group"]
            if family=="floor" and not filename.startswith("floor"):
                continue
            prior[r["arm"],family,int(r["idx"])]=r
    check(len(prior)==7904,"missing old rows")
    original={int(r["idx"]) for r in records(R2/"penetration.csv")
              if r["arm"]=="C" and int(r["inherited_hand"])==1}
    check(len(original)==75,"input failures")
    table=records(root/"by_group.csv")
    index={(r["family"],r["phase"],r["variant"]):r for r in table}
    check(len(table)==len(index),"summary keys")
    watch=records(root/"watch.csv")
    expected=[{k:v for k,v in r.items() if not k.endswith("_sha256")}
              for r in allrows if r["variant"]=="RT6" and r["deep"]=="1"]
    check(len(watch)==75 and watch==expected,"depth watch list")
    for label in VARIANTS:
        rows=[r for r in allrows if r["variant"]==label]
        check(Counter(r["family"] for r in rows)==Counter(SIZES),"scope")
        paths=defaultdict(list)
        for r in rows:
            family=r["family"]
            k=int(r["idx"])
            key=(family,k)
            ref=prior[("C" if label=="C" else "RT",*key)]
            check(r["action"]==ref["action"] and r["turn"]==ref["turn"],"old case")
            if family=="floor":
                check(ref["group"]==r["phase"],"floor pairing")
            else:
                check(all(ref[x]==r[x] for x in ("phase","frames","seed")),"matched pairing")
            for v in ("C","RT"):
                base=data[(v,*key)]
                check(all(r[k]==base[k] for k in ("phase","turn","chain","action","frames","seed")),"pairing")
                if r["turn"]=="1":
                    check(r["source_sha256"]==base["source_sha256"],"initial history")
                check(int(r["same_"+v])==int(r["xyz_sha256"]==base["xyz_sha256"]),"output pair")
                for field in ("task","complete","structure"):
                    check((r[field]=="")== (base[field]==""),"changed scoring coverage")
                    column="vs_"+v+("" if field=="task" else "_"+field)
                    check(int(r[column])==int(r[field] or 0)-int(base[field] or 0),"mismatched difference")
                    if label=="RT6" and r[field]!="":
                        check(int(r[field])>=int(base[field]),f"{field} lost vs {v} at {key}")
            for col in ("task","structure","complete","deep","seam_fail"):
                old=ref.get(col,"")
                check(r["r2_"+col]==old and (old=="")== (r[col]==""),"archive alignment")
                if old!="" and col in ("task","complete","structure") and label=="RT6":
                    check(int(r[col])>=int(old),f"lost vs published RT at {key}")
            check(r["seam_fail"]=="0" and float(r["seam_deg_s"])<=720 and
                  float(r["joint_cm"])<=16 and float(r["root_cm"])<=8.5, "join")
            check(math.isfinite(float(r["min_cm"])) and float(r["fk_mm"])<0.1,"geometry")
            check((family=="floor" and k in original)==bool(int(r["deep"])),"penetration id changed")
            check(r["added"]==r["cleared"]=="0", "depth changes")
            check(r["over_steps"]=="0" and all(float(r[k+"_peak"])<=1000 and r[k+"_over"]=="0"
                  for k in JOINTS),"upper limb rate")
            paths[(family,r["chain"])].append(r)
        for path in paths.values():
            check([int(r["turn"]) for r in path]==list(range(1,len(path)+1)), "turn order")
            check(all(x["tail_sha256"]==y["source_sha256"] for x,y in zip(path,path[1:])), "broken hand-off")
        check(Counter(r["phase"] for r in rows if r["family"]=="floor")==
              Counter(primary=600,swap=600,novel=192,crossed=256,turns=112,stability=256),"floor scope")
        for family in ("all",*SIZES):
            series=[r for r in rows if family in ("all",r["family"])]
            for phase in ({"all"} if family=="all" else {"all"}|{r["phase"] for r in series}):
                group=[r for r in series if phase in ("all",r["phase"])]
                sm=index[family,phase,label]
                check(len(group)==int(sm["n"]),"group count")
                for a,b in (("task","tasks"),("structure","structure"),("complete","complete"),
                            ("deep","deep"),("seam_fail","seam"),("same_RT","same_RT")):
                    check(sum(int(x[a] or "0") for x in group)==int(sm[b]),"group totals")
                for a,b in (("task","scored"),("structure","checked"),("complete","extra")):
                    check(sum(x[a]!="" for x in group)==int(sm[b]),"group denominators")
                for a in ("joint_cm","root_cm","seam_deg_s","fk_mm","delta_RT_mm"):
                    col="max_delta_RT_mm" if a=="delta_RT_mm" else a
                    check(max(float(x[a]) for x in group)==float(sm[col]),"physical maxima")
                for v in ("C","RT"):
                    for delta,word in ((1,"gain"),(-1,"loss")):
                        check(sum(int(x["vs_"+v])==delta for x in group)==int(sm[word+"_"+v]),"outcome changes")
                for a in JOINTS:
                    check(max(float(x[a+"_peak"]) for x in group)==float(sm[a+"_peak"]),"joint peaks")
        print(label, "3952 histories, unchanged 75 inherited depth IDs, no new depth/joins/speed failures")
    chains=records(root/"chains.csv")
    check(len(chains)==len({(r["variant"],r["family"],r["chain"]) for r in chains})==408*3,"chains")
    for tag in VARIANTS:
        check(Counter((r["family"],r["kind"]) for r in chains if r["variant"]==tag)==
              Counter({("standing","multi"):128,("standing","down"):256,
                       ("natural","multi"):8,("natural","down"):16}),"chain membership")
    for row in chains:
        seq=[r for r in allrows if (r["family"],r["chain"],r["variant"])==
             (row["family"],row["chain"],row["variant"])]
        check(len(seq)==3 and [r["phase"] for r in seq] in (["multi"]*3,["down","seated","up"]), "phases")
        check(all(r["structure"]=="1" for r in seq) and row["structure"]=="1", "chain structure")
        expected="" if any(r["task"]=="" for r in seq) else str(min(int(r["task"]) for r in seq))
        check(row["task"]==expected,"chain semantic coverage")
    print("408 three-turn chains per arm, 256+16 stand/sit/stand chains")

def percentile(a,p):
    ranks=sorted(a)
    i=(len(ranks)-1)*p
    j=int(i)
    return ranks[j]+(i-j)*(ranks[min(j+1,len(ranks)-1)]-ranks[j])

def close(x,y):
    return abs(float(x)-float(y))<0.00001

def check_latency(root):
    launches=records(root/"launches.csv")
    table=records(root/"timing.csv")
    sel={(int(r["block"]),r["variant"]):r for r in launches}
    check(len(sel)==len(launches)==18 and len(table)==3456, "launches and durations")
    check(len(set(r["schedule_sha256"] for r in launches))==1,"input schedule")
    for b,order in enumerate(itertools.permutations(VARIANTS)):
        for j,variant in enumerate(order):
            l=sel[b,variant]
            check(int(l["position"])==j and int(l["graph_replays"])==16 and
                  float(l["peak_mm"])<1 and "4090" in l["gpu"],"launch metadata")
            if variant!="C":
                check(l["transport_sha256"]==(RUNTIME if variant=="RT6" else PARENT),"wrong transport")
                check(l["worker_sha256"]==load(HERE/"selection.json")["runtime"]["entry.py"],"wrong worker")
    pairs={(int(r["block"]),r["variant"],int(r["request"]),int(r["hot"])):r for r in table}
    check(len(pairs)==3456,"duplicate times")
    for i in range(96):
        q=pairs[0,"C",i,0]
        check(q["group"]==("stock" if i<80 else "focus"),"group")
        for b,v,h in itertools.product(range(6),VARIANTS,(0,1)):
            r=pairs[b,v,i,h]
            check(all(q[k]==r[k] for k in ("input_sha256","i","seed","group","frames")),"unpaired request")
            check(r["hash"]==pairs[0,v,i,0]["hash"],"cache/launch changed result")
            check(r["position"]==sel[b,v]["position"],"launch order")
            check(float(r["ms"])>0 and math.isfinite(float(r["ms"])) and r["slots"]=="200"
                  and r["launches"]=="16","timing data")
    check(len({r["input_sha256"] for r in table})==96,"timing input coverage")
    stats=records(root/"latency.csv")
    blocks=records(root/"latency_by_block.csv")
    check(len(stats)==36 and len(blocks)==216,"latency summary dimensions")
    observed=set()
    for out in stats+blocks:
        group=out["group"]
        v,ref=out["variant"],out["base"]
        length=int(out["frames"])
        loop=[int(out["block"])] if "block" in out else list(range(6))
        observed.add((group,v,ref,out["hot"],length,out.get("block","all")))
        a=[]
        for b,i in itertools.product(loop,range(96)):
            hot=int(out["hot"])
            row=pairs[b,v,i,hot]
            if row["group"]==group and length in (0,int(row["frames"])):
                a.append((float(row["ms"]),float(pairs[b,ref,i,hot]["ms"])))
        check(len(a)==int(out["pairs"]),"sample count")
        p50,q50=[statistics.median(x) for x in zip(*a)]
        diff=statistics.median(x-y for x,y in a)
        check(close(p50,out["p50_ms"]) and close(diff,out["paired_ms"]),"median")
        if len(loop)==1:
            check(close(q50,out["base_ms"]),"paired block")
        else:
            check(close(q50,out["ref_p50_ms"]) and close(p50-q50,out["marginal_ms"]),"marginals")
            check(close(100*diff/q50,out["paired_pct"]),"relative difference")
            p95,q95=[percentile(x,.95) for x in zip(*a)]
            check(close(p95,out["p95_ms"]) and close(q95,out["ref_p95_ms"]),"p95")
            if not length and v=="RT6":
                print(group, "hot" if hot else "cold", ref, f"paired {diff:+.3f} ms")
                if 100*diff/q50>2:
                    print("Review engineering reference (>2%)")
    check(len(observed)==252,"missing latency cells")

def check_units(root):
    manifest=load(root/"units.json")
    check(manifest["passed"]==manifest["run"]==352 and not manifest["skipped"],"unit tests")
    tests=records(root/"tests.csv")
    check(len({t["test"] for t in tests})==len(tests)==352 and all(t["result"]=="ok" for t in tests),"test roster")
    check(Counter(t["suite"] for t in tests)==Counter(repository=332,round2=11,acceptance=9),"suite counts")
    check(manifest["arm6_guard"] and manifest["tests_sha256"]==sha(root/"tests.csv"), "guard verification")
    check(sha(R2/"arm6_trials.csv")=="a02f646f99deb520278bf57324e6b261e6d30a7d00b7bb31b91858e2d639f816","targeted study")
    prior=records(R2/"arm6_trials.csv")
    targeted={(r["cohort"],r["q"],r["seconds"],r["seed"]):r for r in prior if r["arm"]=="RT6"}
    controls={(r["cohort"],r["q"],r["seconds"],r["seed"]):r for r in prior if r["arm"]=="RT"}
    check(len(targeted)==440 and targeted.keys()==controls.keys(),"prior coverage")
    check(all(all(float(r[k])<=1000 for k in ("elbow","wrist","shoulder_deg_s")) and
              not int(r["seam_fail"]) and not int(r["deep"]) for r in targeted.values()),"prior guard data")
    check(all(all(r[k]==controls[z][k] for k in ("success","strict","both"))
             for z,r in targeted.items()),"target scores")
    print("352 unit tests, six-joint guard and 440 previously reviewed pairs verified")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--evidence",type=Path)
    p.add_argument("parts",nargs="*")
    args=p.parse_args()
    directory=args.evidence or HERE/"evidence"
    funcs=dict(profile=check_profile,history=check_histories,bypass=check_heads,latency=check_latency,units=check_units)
    if not args.evidence and not args.parts:
        for line in (HERE/"SHA256SUMS").read_text().splitlines():
            h,f=line.split("  ",1)
            check((HERE/f).resolve().is_relative_to(HERE) and sha(HERE/f)==h,f)
    for key in args.parts or funcs.keys():
        funcs[key](directory)
    print("Verified", ", ".join(args.parts or funcs.keys()))

if __name__=="__main__":
    main()
