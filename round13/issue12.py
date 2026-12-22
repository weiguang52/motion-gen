"""Private issue #12 replay. Reuse the frozen 200-slot worker and the exact R14 starts."""
import argparse
import os
from pathlib import Path
import subprocess

from round1.codec import check, read_npz, sha256
from round3.protocol import load_json, write
from round5.loopback import benchmark, verify_archive
from round10.binding import verified
from round11.binding import lock
from round12.histories import read
from round12.plan import load as schedule
from round13.audit import identity_for
from round13.client import capture, session, setup
from round13.paths import root

PROMPTS = {
    "leg_l": "A person lifts their left leg forward and puts it back down.",
    "leg_r": "A person lifts their right leg forward and puts it back down.",
    "knee_l": "A person raises their left knee high and lowers it again.",
    "knee_r": "A person raises their right knee high and lowers it again.",
    "jump": "A person jumps straight up in place and lands on both feet.",
    "kick": "A person kicks forward with their right foot and returns to standing.",
    "squat": "A person performs a deep squat and stands back up.",
    "march": "A person marches in place, lifting their knees alternately.",
    "lunge": "A person lunges forward with their left leg and steps back.",
    "balance": "A person balances on their left foot with their right foot off the floor.",
    "walk": "A person walks a few steps forward.",
    "turn": "A person turns around to face the opposite direction.",
    "wave": "A person waves their right hand.",
    "clap": "A person claps both hands together.",
    "salute": "A person salutes with their right hand.",
    "nod": "A person nods their head gently.",
}


# Independent wording and duration stress set. Neither prompt IDs nor
# diagnostics are imported by the model or used to select a sample.
EXTRA = {
    "leg_l": "A person slowly raises the left leg in front of the body.",
    "leg_r": "A person slowly raises the right leg in front of the body.",
    "knee_l": "Someone brings the left knee up towards the chest.",
    "knee_r": "Someone brings the right knee up towards the chest.",
    "jump": "A person bends both knees, leaps into the air and lands.",
    "kick": "A person kicks a ball with their right foot.",
    "squat": "A person squats low and returns to an upright position.",
    "march": "A person steps in place, moving the left and right foot in turn.",
    "balance": "A person lifts the right foot off the ground and balances on the left leg.",
}


def stress():
    return [dict(case_id=f"{pid}_{n}_{key}-1", chain=f"{pid}_{n}_{key}", turn=1,
                 phase="single", action=key, text=text, n=n,
                 seed=1521000+100*i+j, prefix=pid)
            for i, pid in enumerate(("N01", "N02", "N03", "N04"))
            for n in (75, 180) for j, (key, text) in enumerate(EXTRA.items())]


def natural():
    source = Path(os.environ["K14"])
    check(sha256(source/"plan.json") == "48d1cf8cf450370d086972d9d27c5e8f7837b378d6fd81ff7db8d607dc32cb05",
          "unexpected R14 schedule")
    plan = load_json(source/"plan.json")
    check(sha256(source/"starts.npz") == plan["starts"], "unexpected R14 starts")
    return plan["rows"], read_npz(source/"starts.npz")


def design():
    rows = []
    for i in range(4):
        pid = f"N{i+1:02d}"
        for j, (key, prompt) in enumerate(PROMPTS.items()):
            chain = pid+"_"+key
            rows.append(dict(case_id=chain+"-1", chain=chain, turn=1, phase="single",
                             action=key, text=prompt, n=90, seed=1520000+100*i+j, prefix=pid))
    return rows


def run(mode, seed):
    role = "r13_"+seed
    top = Path(__file__).resolve().parents[1]
    check(os.environ["CUDA_VISIBLE_DEVICES"] == "0" and Path(os.environ["M"]) == top, "isolated GPU 0 only")
    subprocess.run(["git", "diff", "--quiet", "c77c2a39", "--", "serve", *["round"+str(i) for i in range(1, 13)]],
                   check=True, cwd=top)
    identity = identity_for(role)
    src = Path(os.environ["ORIG"])/"code"
    entry = top/"round13/entry.py"
    check(verify_archive(src) == identity["archived"] and identity["slots"] == 200, "source")
    _, model = verified(int(seed), "cpu")
    check(identity["adapter"] == model["sha256"] == lock()["models"][seed], "adapter")
    natural_rows, starts = natural()
    folder = root()
    rows = design()
    if mode == "full":
        rows += stress()+natural_rows
    write(folder/"design.json", rows)
    write(folder/"identity.json", identity)
    print("READY", role, mode, folder, flush=True)
    if mode == "probe":
        with session(role, folder, src, entry) as conn:
            capture(conn, role, folder, rows, starts, identity, step=8)
        return
    plan = schedule()
    _, origins = read()
    past = {pid: dict(hy=value) for pid, value in origins.items()}
    past.update(P01=past["S01"], P11=past["S02"])

    def replay(client, url, send, name, inputs, out):
        conn = (client, url, send)
        for key, tasks, history in (("special", design(), starts), ("stress", stress(), starts),
                                    ("natural", natural_rows, starts),
                                    ("legacy", plan["rows"], origins)):
            dest = folder/key
            dest.mkdir()
            capture(conn, role, dest, tasks, history, identity, step=64)

    logs = benchmark(role, folder, plan["traffic"], past, src, True, entry=entry,
                     scratch=setup(src), replay=replay)
    hello = load_json(folder/"startup.json")
    check(len(logs) == 160 and hello["profile_launches"] == 16 and len(hello["probes"]) == 7,
          "incomplete benchmark")
    print("FULL_COMPLETE", role)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("probe", "full"))
    p.add_argument("seed", choices=("20261213", "20261214"))
    args = p.parse_args()
    run(args.mode, args.seed)
