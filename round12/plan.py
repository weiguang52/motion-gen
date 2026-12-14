"""One protocol for both training seeds and both models. No action ID enters generation."""
from collections import Counter
import argparse

from round1.benchmark import ACTIONS
from round1.codec import check, sha256
from round3.protocol import load_json
from round5.clean import digest
from round11.challenge import TASKS, frozen
from .histories import read
from .paths import root, code, record, previous

COMMON = dict(ACTIONS)
CN = dict(zip(COMMON, ("挥右手", "挥左手", "向右指", "向左指", "抱臂", "双臂展开", "点头", "摇头",
                       "耸肩", "拍手")))
OOD = {k: (a, b) for k, cn, rubric, _, a, b in TASKS}
CN.update({k: cn for k, cn, *_ in TASKS})
CN.update(sit="坐到地上", rise="起立站稳")
RUBRIC = {k: criterion for k, _, criterion, *_ in TASKS}
SIT = (
    "A person sits down on the floor.",
    "A person sits on the floor.",
    "A person stands upright, sits down on the ground and remains seated.",
    "A person lowers from standing to a seated position on the ground.",
)
RISE = "A person gets up from the floor and remains standing."
SERIES = (
    ("wave_r", "nod", "open"), ("point_l", "shrug", "clap"),
    ("shake", "arms", "point_r"), ("wave_l", "open", "nod"),
    ("comb", "scarf", "zip"), ("phones", "dental", "cough"),
    ("sleep", "nose", "towel"), ("piano", "drums", "flute"),
)
LENGTHS = (90, 180)


def prompt(key, form=0, cue=0):
    words = COMMON[key] if key in COMMON else OOD[key][form]
    return ("A person "+words+".", "A person "+words+" while standing.",
            "While standing, a person "+words+".")[cue]


def design(pids):
    rows = []
    def add(chain, turn, phase, action, text, n, seed, **extra):
        rows.append(dict(case_id=chain+"-"+str(turn), chain=chain, turn=turn, prefix=pid,
                         phase=phase, action=action, text=text, n=n, seed=seed, **extra))

    for i, pid in enumerate(pids):
        # Full duration crossover. Balance lexical cue and formulation within wrist-speed strata.
        for a, key in enumerate((*COMMON, *OOD)):
            form = ((i//4+a) % 2) if key in OOD else 0
            cue = (i//2+a) % 2
            for d, n in enumerate(LENGTHS):
                add(f"U{pid[1:]}_{a:02d}_{d}", 1, "single", key, prompt(key, form, cue), n,
                    1200000+i*100+a, cue=cue, form=form)
        for b, actions in enumerate(SERIES):
            for j, key in enumerate(actions):
                form = ((i//2+b+j) % 2) if key in OOD else 0
                add(f"M{pid[1:]}_{b}", j+1, "multi", key, prompt(key, form), LENGTHS[(i//2+b+j) % 2],
                    1300000+i*100+3*b+j, series=b, cue=0, form=form)
        # Each four-way wording comparison shares the exact same prefix, seed, next requests
        # and duration. No replacing failed seats with ground truth. Include both task families.
        for d, n in enumerate(LENGTHS):
            for noise in (0, 1):
                group = f"{pid[1:]}_{d}_{noise}"
                seed = 1400000+i*100+noise*10
                order = list(COMMON) if (noise+i//2+d) % 2 == 0 else list(OOD)
                key = order[(i+d*7) % len(order)]
                for f, instruction in enumerate(SIT):
                    chain = f"C{group}_{f}"
                    args = dict(form=f, pair=group, noise=noise, down_frames=n)
                    add(chain, 1, "down", "sit", instruction, n, seed, **args)
                    add(chain, 2, "seated", key, prompt(key, (i//2+d) % 2), LENGTHS[(i//2+d) % 2],
                        seed+1, **args)
                    add(chain, 3, "up", "rise", RISE, LENGTHS[(i//4+d) % 2], seed+2, **args)
    validate(rows)
    return rows


def validate(rows):
    check(Counter(r["phase"] for r in rows) == dict(single=704, multi=384,
          down=256, seated=256, up=256) and len({r["case_id"] for r in rows}) == len(rows),
          "incomplete protocol")
    check(len({r["chain"] for r in rows}) == 1088 and
          all(r["n"] in LENGTHS and r["action"] in CN for r in rows), "bad timeline")
    for phase in ("single", "multi", "down", "seated", "up"):
        cells = Counter(r["n"] for r in rows if r["phase"] == phase)
        check(cells[90] == cells[180], "unequal lengths")
    check(len({r["action"] for r in rows if r["phase"] == "multi"}) == 22, "multi coverage")
    check(len({r["action"] for r in rows if r["phase"] == "seated"}) == 22, "seated coverage")


def traffic(pids):
    # Separate cold/hot pairs on real standing tails. No finished-response cache.
    texts = [prompt(key, 0, c) for key in COMMON for c in range(3)]
    texts += [prompt(key, f, c) for key in OOD for f in range(2) for c in range(2)]
    texts += list(SIT[:2])
    check(len(set(texts)) == len(texts) == 80, "duplicate timing phrases")
    return [dict(prefix=pids[(i*7+i//16) % 16], num_frames=LENGTHS[i % 2], seed=1500000+i, text=t)
            for i, t in enumerate(texts)]


def freeze(verify=False):
    histories, _ = read()
    pids = [h["prefix"] for h in histories]
    rows = design(pids)
    vocab = frozen()
    check(vocab["families"] == digest(TASKS), "changed R11 reservations")
    cases = dict(rows=rows, traffic=traffic(pids), sha256=digest(rows),
                 sources=sha256(root()/"histories.json"), exclusion=sha256(previous()/"challenge.json"),
                 prior_vocab=vocab["source"]["size"], training_steps=0, code=code("paths", "plan", "histories"))
    record(root()/"plan.json", cases, verify)
    print("PLAN", len(rows), len(cases["traffic"]), cases["sha256"])


def load():
    d = load_json(root()/"plan.json")
    check(d["sha256"] == digest(d["rows"]) and d["sources"] == sha256(root()/"histories.json") and
          d["exclusion"] == sha256(previous()/"challenge.json") and
          d["code"] == code("paths", "plan", "histories"), "plan drift")
    validate(d["rows"])
    return d


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    freeze(p.parse_args().verify)
