"""Choose one common checkpoint on development histories only. No held exports are read."""
from collections import Counter
from pathlib import Path

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round5.clean import digest
from round7.learn import SEEDS
from round8.pilot import roster as pilot
from .clearance import identity
from .sources import root, eighth, ninth
from .binding import recipe
from .bridge import roster
from .learn import weights
from .pilot import scores

STAGES = ("w1760", "c120", "c360", "c720")


def preference(mesh, reports):
    # A research export may still be required when development fails.
    # Never use this list to claim acceptance or choose individual draws.
    a, b = mesh["study"], mesh["display"]
    contact = sum(c["any_hit"] for c in mesh["contact"].values())
    totals = [reports[str(seed)]["aggregate"] for seed in SEEDS]
    arcs = sum(v["wave"]["full"] for v in totals)
    repeated = sum(v["point"]["repeated"] for v in totals)
    single = sum(v["point"]["single"] for v in totals)
    recoil = sum(v["wave"]["quick"] for v in totals)
    width = sum(v["wave"]["width_cm"] for v in totals)/2.
    main = (a["seams"] == 528 and a["shake"]+a["nod"] >= 80 and
            a["repeat"] >= 42 and a["passed"] >= 480 and b["salute"] >= 40)
    # Balanced diagnostics among eligible trials. "Single" also requires
    # a stationary plateau, so a missing reach cannot win by being still.
    scoreset = [arcs/96., single/96., (96-repeated)/96., a["short"]/32.,
                (a["point_l"]+a["point_r"])/96., a["repeat"]/48., b["salute"]/48.]
    rank = [int(main and not contact), int(main), -contact,
            round(sum(scoreset), 6), -recoil, -abs(round(width-39.41, 3))]
    return dict(priority=rank, screened=bool(rank[0]), arcs=arcs, repeated=repeated, single=single,
                contact_risk=contact, short=a["short"], display_salute=b["salute"], width_cm=width)


def inspect(stage, rows):
    mesh_path = root()/("mesh_safe_"+stage+".json")
    motion_path = root()/("pilot_safe_"+stage+".json")
    mesh, diag = load_json(mesh_path), load_json(motion_path)
    code = Path(__file__).parent
    check(mesh["source"] == identity() and diag["logic"] == sha256(code/"metrics.py"),
          "different geometry or diagnostics")
    models = {}
    count = Counter()
    for seed in SEEDS:
        path = root()/"dev"/f"safe_{stage}_{seed}"
        src = path/"scores.json"
        doc = load_json(src)
        arm = diag[str(seed)]
        _, w = weights(seed, "cpu", stage)
        check(sha256(src) == arm["source"] and arm["model"] == w["sha256"] == doc["meta"]["adapter"]
              and doc["digest"] == digest(rows) and doc["probe"] == sha256(code/"candidate.py")
              and doc["meta"]["shape"] == identity() and len(doc["cases"]) == len(rows) == 264
              and all(doc["cases"][r["case_id"]]["row"] == r for r in rows)
              and len(arm["files"]) == 24 and len(arm["cases"]) == 96
              and all(sha256(path/f) == h for f, h in arm["files"].items()),
              "incomplete development data")
        count.update(scores(doc))
        models[str(seed)] = w["sha256"]
    check(dict(count) == mesh["study"] and all(v["n"] == 48 and v["tested"] == 5520
          for v in mesh["contact"].values()), "uncorroborated development coverage")
    rank = preference(mesh, diag)
    print("DEV", stage, rank, flush=True)
    return dict(**rank, models=models, score=sha256(mesh_path), diagnostic=sha256(motion_path),
                summary={k: v for k, v in mesh.items() if k != "details"})


def decide():
    rows, _ = pilot()
    candidates = {stage: inspect(stage, rows) for stage in STAGES}
    best = max(STAGES, key=lambda k: candidates[k]["priority"])
    return dict(stage=best, approved_for_replay=True, models=candidates[best]["models"],
                screening=candidates[best]["screened"], candidates=candidates, dev=digest(rows),
                code=recipe(), evidence=sha256(eighth()/"calibration.npz"),
                previous=sha256(ninth()/"selection.json"),
                roster={k: digest(v) for k, v in roster().items()})


if __name__ == "__main__":
    obj = decide()
    path = root()/"selection.json"
    if path.exists():
        check(load_json(path) == obj, "selection changed")
    else:
        write(path, obj)
    print("LOCKED", obj["stage"], obj["models"], sha256(path))
