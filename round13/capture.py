"""Two independent launches per weight, and disjoint on-disk inputs for attribution."""
import argparse
import os

from round1.codec import check, sha256
from round3.protocol import write, load_json
from round5.clean import digest
from round5.loopback import benchmark, cases
from round9.bridge import roster
from round11.binding import lock
from round11.challenge import frozen
from round12.histories import read
from round12.plan import load
from .client import runtime, setup, session, capture
from .paths import root, ROLES, folder


def prior_rows():
    jobs = roster()
    check(lock()["roster"] == {k: digest(v) for k, v in jobs.items()}, "floor roster drift")
    jobs["blind"] = frozen()["rows"]
    rows = []
    for tag, values in jobs.items():
        for item in values:
            key, turn = item["case_id"], item.get("turn", 1)
            chain = item.get("chain", key)
            cid = tag+"_"+key
            rows.append(dict(case_id=cid, chain=tag+"_"+chain, turn=turn, prefix=item["prefix_id"],
                       group=tag, item=item, text=item["prompt"], seed=item["seed"], n=item["future_frames"]))
    check(len(rows)==2112 and len(set(r["case_id"] for r in rows))==len(rows), "floor cases")
    return rows


def collect_trace(role, identity, src, entry):
    """Separate from both timing launches. Re-run the actual descent calls."""
    dest = root()/"ablation"/role
    jobs = [r for r in load()["rows"] if r["phase"]=="down"]
    check(len(jobs)==256, "incomplete contact study")
    dest.mkdir(exist_ok=False, parents=True)
    with session(role, dest, src, entry, trace=True) as conn:
        capture(conn, role, dest, jobs, read()[1], identity)
    traces = {f.name:sha256(f) for f in dest.glob("input_*.npy")}
    check(len(traces)==len(jobs), "missing paired endpoints")
    write(dest/"complete.json", dict(trace=traces, responses=sha256(dest/"responses.json"),
          startup=sha256(dest/"startup.json"), jobs=digest(jobs)))


def run(role, phase):
    identity, src, entry = runtime(role)
    os.environ.pop("R13_TRACE", None)
    plan = load()
    prior = prior_rows()
    if phase=="check":
        setup(src)
        print("LOAD_OK", role, identity["adapter"], len(plan["rows"]), len(prior), plan["sha256"])
        return
    if phase=="trace":
        return collect_trace(role, identity, src, entry)
    bypass = load_json(root()/"bypass"/role.split("_")[1]/"summary.json")
    check(bypass["model"]==identity["adapter"] and bypass["code"]==identity["controller"]
          and bypass["equal"]==160 and bypass["semantic"]==110, "bypass required")
    scratch = setup(src)
    _, history = read()
    traffic = plan["traffic"]
    past = {pid: dict(hy=value) for pid, value in history.items()}
    past.update(P01=past["S01"], P11=past["S02"])
    dest = folder(role, phase)
    dest.mkdir(exist_ok=False, parents=True)
    write(dest/"identity.json", identity)
    def replay(client, url, send, name, inputs, out):
        check(name==role and out==dest and inputs is past, "wrong session")
        if phase=="http":
            rows, origins = plan["rows"], history
        else:
            rows = prior
            origins = {k:v["hy"] for k,v in cases()[1].items()}
        capture((client,url,send), role, out, rows, origins, identity)
    logs = benchmark(role, dest, traffic, past, src, True, entry=entry, scratch=scratch, replay=replay)
    hello = load_json(dest/"startup.json")
    check(hello["profile_launches"]==16 and len(hello["probes"])==7 and "4090" in hello["device"]
          and len(logs)==160 and hello["fps"]==30, "unexpected graph or timings")
    write(dest/"complete.json", dict(identity=sha256(dest/"identity.json"),
          traffic=digest(traffic), plan=digest(plan["rows"] if phase=="http" else prior),
          startup=sha256(dest/"startup.json"), timing=sha256(dest/"timing.jsonl"),
          responses=sha256(dest/"responses.json")))
    print("HTTP_COMPLETE", role, phase, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ROLES)
    p.add_argument("phase", choices=("check","http","restart","trace"))
    args = p.parse_args()
    run(args.role, args.phase)
