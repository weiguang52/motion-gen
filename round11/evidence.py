"""Aggregate the sealed comparisons. Do not expose a prompt, prefix, or blind answer key."""
from collections import Counter
import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json
from round5.clean import digest
from .paths import root, tenth, SEEDS, code
from .measures import ROLES, source
from .contacts import CASES


def fmt(x, digits=1):
    return f"{x:.{digits}f}"


def names(role):
    version, seed = role.split("_")
    return version.upper()+" "+"AB"[SEEDS.index(int(seed))]


def med(x):
    return fmt(np.median(x))


def number(row, metric):
    return row["by_action"][metric]["passed"]


def wave_checks(samples):
    """Separate failures of the existing wave definition. Reasons can co-occur."""
    valid = {"turns": lambda a: a >= 1, "width": lambda a: a >= .195, "sweep": lambda a: a >= .145,
             "half": lambda a: 7 <= a <= 35, "lateral": lambda a: a >= .55}
    check(len(samples) > 0, "empty wave group")
    for item in samples:
        check(bool(item["full"]) == all(f(item[k]) for k, f in valid.items()),
              "different full-wave definition")
    return [sum(int(r["full"]) for r in samples),
            *(sum(not f(r[k]) for r in samples) for k, f in valid.items()),
            med([r["raised"]/30 for r in samples]), med([r["width"]*100 for r in samples]),
            med([r["half"]/30 for r in samples])]


def role_summary(role, doc, examples, contacts):
    check(doc["role"] == role and doc["logic"] == code("measures", "onset"), "changed measurement")
    g = doc["summary"]["groups"]
    b = doc["summary"]["bypass"]
    for t, v in doc["motion"].items():
        check(v["parent"] == g[t]["sha256"] == sha256(source(role,t)), "source mismatch")
    name = names(role)
    a, s, x, y, u, l = (g[t]["normalized"] for t in ("primary","swap","crossed","novel","turns","stability"))
    h, k, i, j, t, z = (g[q]["native"] for q in ("primary","swap","crossed","novel","turns","stability"))
    motions = doc["motion"]
    q = motions["crossed"]["by_action"]
    d = doc["shoulder"]
    check(d["n"] == 2016 and x["total"] == 256 and a["side_n"] == s["side_n"] == 80,
          "invalid denominator")
    m = {}
    def save(key, *v):
        m[key] = [name, *v]
    def pair(left, right):
        return f"{left} / {right}"
    save("core", a["expression"], s["expression"], a["side"], s["side"], x["passed"],
         y["passed"], u["chains"]["ok"], l["stress"]["chains"])
    save("native", h["expression"], k["expression"], h["side"], k["side"], i["passed"],
         j["passed"], t["chains"]["ok"], z["stress"]["chains"])
    save("guard", b["equal"], b["semantic"], pair(a["hold"]["passed"],s["hold"]["passed"]),
         pair(a["rise"]["passed"],s["rise"]["passed"]), pair(a["seams"],s["seams"]),
         u["seams"], l["stress"]["joins"], l["stress"]["rise"])
    save("chains", *(u["chains"][str(id)]["ok"] for id in range(3)),
         *(t["chains"][str(id)]["ok"] for id in range(3)),
         g["turns"]["absolute"]["over90"], l["stress"]["yaw90"])
    for key, row in (("primary",a),("swap",s)):
        save(key, *(number(row,act) for act in ("wave_l","wave_r","point_l","point_r","nod",
                                                "shake","clap","arms","open","shrug")))
    for key, row in (("ext",y),("display",j)):
        save(key, *(number(row,act) for act in ("diagonal","drink","overhead","palms","salute","wipe")))
    reasons = list(motions["novel"]["direction"].values())
    count = Counter(k for v in reasons for k in v["reason"].split("+"))
    save("angle", count["hit"], count["height"], count["side"], count["distance"],
         count["motion"], count["timing"], med([v["above_cm"] for v in reasons]))
    save("wave", q["wave"]["full"], q["wave"]["joint"],
         *(q["wave_"+side+"_"+str(n)]["full"] for n in (90,180) for side in ("l","r")),
         fmt(q["wave"]["width_cm"]), fmt(q["wave"]["half"]/30,2),
         motions["stability"]["by_action"]["wave"]["full"])
    short = [r for r in motions["crossed"]["items"].values()
             if r["task"]=="wave_l" and r["length"]==90]
    check(len(short)==32, "different short-left group")
    save("short", *wave_checks(short))
    save("point", q["point"]["single"], q["point"]["joint"], q["point"]["repeated"],
         *(q["point_"+side+"_"+str(n)]["single"] for n in (90,180) for side in ("l","r")),
         fmt(q["point"]["hold"]/30,2))
    save("clap", *(f(v) for v in (a,s) for f in (lambda r: number(r,"clap"),
         lambda r: r["cadence"]["repeat"],lambda r:fmt(r["cadence"]["intervals_s"][1],3) if r["cadence"]["intervals_s"] else "—")))
    save("launch", *(fmt(v) for v in d["release"]), d["release_events"], d["onset_events"],
         d["join_events"], d["later_events"], d["peak_events"])
    save("joint", fmt(d["join"][-1]), fmt(d["onset"][-1]), fmt(d["later"][-1]),
         fmt(d["global_onset"][-1]), fmt(d["change"][-1]), fmt(d["wrist_cm"][-1]), fmt(d["start_cm"][-1]))
    save("burst", *(motions[tag]["shoulder"]["release_events"]
                    for tag in ("primary","swap","crossed","novel","turns","stability")))
    for index in (95,91):
        r = examples[index-1]
        check(r["tag"] == "crossed" and int(r["key"].split("_")[0]) == index
              and len(r["ids"]) == 1, "different review index")
        key = r["ids"][0]
        v = motions["crossed"]["all_items"][key]
        side = motions["crossed"]["items"][key]
        check(v["action"] == ("wave_r" if index == 95 else "point_r") and side["length"] == 90,
              "different clip")
        save("item"+str(index), fmt(v["join"]), fmt(v["release"]), fmt(v["later"]),
             fmt(v["wrist_cm"]), int(side["display"]), int(side["full" if index == 95 else "single"]))
    p1, p2 = g["primary"], g["swap"]
    totals = []
    for term in ("feet5","hands5"):
        totals.append(pair(p1["mesh"][term],p2["mesh"][term]))
    for term in ("hand_entry","hand_later","hand10","over90","fast"):
        totals.append(pair(p1["absolute"][term],p2["absolute"][term]))
    save("safety", *totals)
    check(contacts["role"] == role, "different mesh audit")
    touched = []
    for tag, action in CASES:
        field = "swap_clap" if tag == "swap" else action
        rec = contacts["results"][field]
        check(rec["source"] == g[tag]["sha256"], "different contact inputs")
        touched.append(rec["stats"]["any_hit"])
    save("contact", *touched)
    return m


def histories(roles=ROLES):
    out = {}
    examples = load_json(tenth()/"review"/"plan.json")["rows"]
    for role in roles:
        c = root() if role.startswith("r11_") else tenth()
        values = role_summary(role, load_json(root()/"measures"/(role+".json")), examples,
                              load_json(c/"contact"/(role+".json")))
        for key, row in values.items():
            out.setdefault(key, []).append(row)
    return out


def effect(x):
    a,b = x.get("interval_pp",x.get("ci"))
    v = x.get("delta_pp",x.get("pp"))
    return f"{v:+.1f} [{a:+.1f}, {b:+.1f}]"


def comparisons():
    data = load_json(root()/"paired.json")
    result = []
    for role in ROLES[-2:]:
        for prev, x in data[role].items():
            a = x["scores"]
            b = x["paired"]
            row = [names(role)+" − "+names(prev)]
            row.extend(effect(a[tag]["uncertainty"]) for tag in ("primary", "swap", "crossed"))
            for key, label in (("crossed_wave","full"), ("crossed_point","single")):
                stat = b[key][label]
                row.extend([effect(stat), str(stat["gains"])+" / "+str(stat["losses"])])
            result.append(row)
    return result


def masked():
    d = load_json(root()/"blind_metrics.json")
    a = load_json(root()/"challenge.json")
    check(a["plan"] == d["plan"] == digest(a["rows"]) and d["semantics"] is None
          and d["code"] == code("blind"), "different blind plan")
    out = []
    for role, v in d["received"].items():
        check(v["n"] == 96 and v["source"] == sha256(root()/"private"/role/"received.json"),
              "missing blind evidence")
        h = v["shoulder"]
        out.append([names(role), v["n"], v["seam"], v["floor"], h["release_events"],
                    fmt(h["release"][1]), fmt(h["release"][-1]), h["later_events"], fmt(v["wrist_cm"])])
    return out


def latency():
    doc = load_json(root()/"performance.json")
    table, lengths, guards, paired = [], [], [], []
    check(doc["columns"] == ["cold","hot"] and doc["code"] == code("timing")["timing"], "changed clock")
    for seed, item in doc["runs"].items():
        for role, speed in item["stats"].items():
            name = names(role)
            def pair(a):
                return " / ".join(fmt(z,2) for z in a)
            def both(stage, span=0):
                return [speed[stage][str(span)+"_"+mode]["latency_ms"] for mode in ("hot","cold")]
            table.append([name, *(pair(v) for t in ("first","repeat") for v in both(t)), speed["hash_matches"]])
            for stage in ("first","repeat"):
                trial = "restart" if stage == "repeat" else ("fresh" if role.startswith("r10_") else "http")
                start = load_json(root()/trial/role/"startup.json")
                adj = name+(" 首轮" if stage == "first" else " 重启")
                lengths.append([adj, *(pair(v) for n in (90,180) for v in both(stage,n))])
                probes = start["probes"]
                errors = [v.get("merged_vs_compiled", v.get("unmerged_vs_compiled"))["max_mm"] for v in probes]
                guards.append([adj, start["profile_launches"], len(probes), fmt(max(errors),5),
                               fmt(start["startup_wall_s"]), fmt(start["compile_s"])])
        for stage, row in item["delta"].items():
            x = row["0"]
            def ci(i):
                a,b = x["ci"][i]
                return f"{x['median'][i]:+.2f} [{a:+.2f}, {b:+.2f}]"
            paired.append(["AB"[SEEDS.index(int(seed))]+(" 首轮" if stage == "first" else " 重启"),
                           x["n"], ci(1), ci(0)])
    return dict(timing=table, duration=lengths, parity=guards, latency_ci=paired)


def diagnostic():
    cov = load_json(root()/"coverage.json")
    data, draws = [], []
    for v, fields in cov["sources"].items():
        for k,m in fields.items():
            data.append([v.upper()+" "+k,m["n"],m["groups"],m["actors"],m["uncoded"],
                         m["length"]["90"],m["length"]["180"],m["core"]["180"],
                         m["full"] if k.startswith("wave") else "—",
                         m["text_up"] if k.startswith("point") else "—",
                         m["motion_up"] if k.startswith("point") else "—"])
    for k, items in cov["draws"].items():
        phase, seed = k.split("_")
        name = ("W" if phase=="window" else "C")+" "+"AB"[SEEDS.index(int(seed))]
        for key in ("wave_l","wave_r","point_l","point_r","clap","salute_r"):
            a = items[key]
            draws.append([name+" "+key, a["n"], a["groups"], a["reflected"], a["short"], a["full"], a["high"]])
    modes = {"r8":"R8","r9":"R9","win":"仅 W","full":"R10","no_edge":"不约束手臂","wide":"20 帧",
             "narrow":"8 帧","last":"仅末步","first":"仅前 15 步"}
    trace = load_json(root()/"isolation.json")["results"]
    probes, capacity, parts, quality, basis = [], [], [], [], []
    for mode, label in modes.items():
        a,b = (trace[str(s)][mode]["summary"] for s in SEEDS)
        row = [label, a["events"], b["events"], fmt(a["peak"][-1]),fmt(b["peak"][-1]),
               fmt(a["join"][-1]),fmt(b["join"][-1])]
        probes.append(row)
    for s, label in zip(SEEDS, "AB"):
        full = trace[str(s)]["full"]["summary"]
        for step in (0,7,14,15):
            v = full["trace"][step]["edge"]
            basis.append([label+" · "+str(step+1), fmt(v["event"]["sigma"][0],4),
                         fmt(v["quiet"]["sigma"][0],4), fmt(v["event"]["peak"][0]),
                         fmt(v["quiet"]["peak"][0]), v["events"], v.get("common","—")])
        params = load_json(root()/f"capacity_{s}.json")
        check(params["logic"] == code("capacity"),"changed capacity diagnostic")
        for time, values in params["levels"].items():
            def line(k):
                a = values[k]
                return [label+" "+(time if k=="all" else k),a["n"],a["frames"],
                        *(fmt(a["degrees"][t],2) for t in ("r8","r9","w","c")),
                        fmt(a["w_unreachable"]*100,2),fmt(a["c_unreachable"]*100,2),a["context_hits"]]
            capacity.append(line("all"))
            if time=="0.5":
                parts.extend(line(k) for k in ("wave","point","clap","salute","arms","shrug","open","context"))
    selected = load_json(root()/"selection.json")
    for stage in ("r10",*selected["candidates"]):
        stats = load_json(root()/f"trial_{stage}.json")["results"]
        for s, label in zip(SEEDS,"AB"):
            v = stats[str(s)]
            quality.append([stage+" "+label, v["study"]["passed"], v["study"]["seams"],
                            v["arms"]["wave"]["full"],v["arms"]["point"]["single"],
                            v["study"]["repeat"],v["display"]["salute"],fmt(v["speed"]["join"][-1]),
                            fmt(v["speed"]["release"][-1]),fmt(v["speed"]["change"][-1])])
    return dict(sources=data, exposure=draws, stages=probes, capacity=capacity, components=parts, trials=quality, basis=basis)


def tables():
    doc = histories()
    doc.update(diagnostic())
    doc.update(latency())
    doc["pairs"] = comparisons()
    doc["blind"] = masked()
    return doc
