from common import *
import base64, subprocess, requests, fcntl
from round5.loopback import connection, service, verify_archive
from round8.pilot import roster
from round14.replay import load
from round12.histories import rigs
from round11.binding import lock
from round9.bridge import fingerprint
from round1.codec import sha256

role = "r13_20261213"
mode = sys.argv[1]
assert mode in ("formal", "confirm", "both")
assert not os.getenv("WAVE_TEST_MODE")
src = Path(os.environ["ORIG"]) / "code"
assert verify_archive(src) == 72
sys.path.insert(0, str(src))
import serve.hymotion_backend
import serve.generate_server

assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
guard = (D / "run.lock").open("a")
fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
assert (
    int(
        subprocess.check_output(
            "nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits".split()
        )
    )
    > 19200
)
out = D / "logs" / time.strftime("r%Y%m%d_%H%M%S")
out.mkdir()
assert json.loads((D / "plan.json").read_text())["transport"] == os.environ.get("ISSUE13_TRANSPORT", "1")
freeze = dict(
    sha=sha256(D / "plan.json"),
    files={
        p: sha256(D / p)
        for p in (
            "entry.py",
            "policy.py",
            "common.py",
            "driver.py",
            "score_base.py",
            "audit.py",
            "transport.py",
        )
    },
)
if (D / "lock.json").is_file():
    assert json.loads((D / "lock.json").read_text()) == freeze
else:
    write(D / "lock.json", freeze)
(D / "tele").mkdir(exist_ok=True)
os.environ.pop("R13_TRACE", None)
plan = load()[2]
hist = {"N01": plan["N01"]}
for k, y in roster()[1].items():
    hist[k] = y["hy"]
floor = sorted(set(hist) - {"N01"})
assert len(floor) == 2
study = rigs()[0]
meta = lock()
assert meta["stage"] == "b18", meta["stage"]
sha = meta["models"]["20261213"]
write(
    out / "ref.json",
    dict(
        variant=role,
        sha=sha,
        stage=meta["stage"],
        source=os.environ["M"],
        base=sha256(Path(os.environ["HYC"]) / "latest.ckpt"),
        prefixes={k: fingerprint(x) for k, x in hist.items()},
        wrapper=sha256(D / "entry.py"),
        driver=sha256(Path(__file__)),
    ),
)
np.savez(out / "histories.npz", **hist)
print("launch", out, sha, meta["stage"])
from round8.data import parent, TEXT

write(out / "captions.json", json.load(open(parent() / "teacher/manifest.json"))["captions"] + TEXT)
write(out / "code.json", {s: sha256(D / s) for s in ["policy.py", "entry.py", "common.py", "driver.py"]})
worker, hello = connection(role, out, src, True, entry=D / "entry.py", scratch=D / "tmp")
try:
    assert hello["profile_launches"] == 16 and len(hello["probes"]) == 7
    write(out / "startup.json", hello)
    print("ready", hello["startup_wall_s"], hello["memory_gib"])
    server, thread, sock = service(worker, role)
    try:
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/generate"
        with requests.Session() as client:
            client.trust_env = False
            todo = []
            if mode in ("both", "formal"):
                order = ["L5", "P5", "P4", "L4"] + [
                    q for q in prompts if q not in {"L5", "P5", "P4", "L4"}
                ]
                todo.extend((n, q, seeds) for n in [90, 180] for q in order)
            if mode in ("both", "confirm"):
                todo.extend((n, q, holdout) for n in [90, 180] for q in extra)
            for n, q, batch in todo:
                text = prompts[q]
                for arm in arms:
                    for j, seed in enumerate(batch):
                        pid = floor[j % 2] if q.startswith("F") else "N01"
                        x = hist[pid]
                        case = name(arm, q, n, seed)
                        f = D / "raw" / (case + ".npy")
                        tf = D / "tele" / (case + ".json")
                        if f.exists() and tf.exists():
                            old_info = json.loads(tf.read_text())
                            assert (
                                old_info["sha256"] == sha256(f)
                                and old_info["case"] == case
                                and old_info["text"] == text
                            )
                            continue
                        packet = dict(
                            text=text,
                            num_frames=n,
                            seed=seed,
                            sampling_steps=16,
                            guidance_scale=5.0,
                            use_cache=False,
                            history=base64.b64encode(x.astype("<f4").tobytes()).decode("ascii"),
                        )
                        ctl = dict(case=case, arm=arm, prefix=pid, seed=seed, n=n, text=text, q=q)
                        write(D / "control.json", ctl)
                        resp = client.post(url, json=packet, timeout=120)
                        assert (
                            resp.status_code == 200 and resp.headers.get("X-Motion-Cache") == "BYPASS"
                        ), (case, resp.status_code, resp.content[:160])
                        d = check(resp.content, q, n, seed)
                        m = d["segment_meta"][0]
                        assert (
                            m["graph_replays"] == m["model_forward_calls"] == 16
                            and m["prefix_frames"] == 20
                            and m["history_origin"]
                            and m["adapter"] == sha
                            and d["variant"] == role
                        )
                        tel = json.loads((D / "last_telemetry.json").read_text())
                        assert all(tel[k] == v for k, v in ctl.items())
                        assert (
                            tel["state"] == (2 if q.startswith("F") else 1)
                            and tel["intent"] == 1
                            and m["support_to"] == tel["state"]
                            and m["transfer"] == 0
                        ), (case, tel["intent"], tel["state"])
                        if j == 0:
                            print(
                                time.strftime("%T"),
                                q,
                                n,
                                arm,
                                "redirect",
                                tel["changed"],
                                "tail",
                                tel["release"],
                                "key",
                                tel["old_top"][0][0],
                                "->",
                                tel["top"][0][0],
                                "mass",
                                round(tel["mass"], 4),
                            )
                        if arm == "C" and os.environ.get("PREV"):
                            prev = Path(os.environ["PREV"]) / "raw" / f.name
                            if prev.exists():
                                orig = np.load(prev, allow_pickle=True).item()
                                tel["ref_mm"] = float(
                                    np.linalg.norm(orig["motion"] - d["motion"], axis=2).max() * 1000.0
                                )
                                assert tel["ref_mm"] < 0.1, ("C drift (mm)", tel["ref_mm"])
                        tel["sha256"] = hashlib.sha256(resp.content).hexdigest()
                        with f.open("xb") as fp:
                            fp.write(resp.content)
                        write(tf, tel)
            print("ALL COMPLETE", mode)
    finally:
        server.should_exit = True
        thread.join(12)
        sock.close()
finally:
    worker.close()
