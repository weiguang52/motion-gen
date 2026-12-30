from common import *
import base64, subprocess, requests, fcntl, threading
from round5.loopback import connection, service, verify_archive
from round8.pilot import roster
from round14.replay import load
from round12.histories import rigs
from round13.client import labels
from round11.binding import lock
from round10.binding import verified
from round9.bridge import fingerprint
from round1.codec import sha256

role = "r13_20261213"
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
(D / "mechanism_raw").mkdir(exist_ok=True)
(D / "mechanism_tele").mkdir(exist_ok=True)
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
        wrapper=sha256(D / "entry_probe.py"),
        driver=sha256(Path(__file__)),
    ),
)
np.savez(out / "histories.npz", **hist)
print("launch", out, sha, meta["stage"])
worker, hello = connection(role, out, src, True, entry=D / "entry_probe.py", scratch=D / "tmp")
try:
    assert hello["profile_launches"] == 16 and len(hello["probes"]) == 7
    write(out / "startup.json", hello)
    print("ready", hello["startup_wall_s"], hello["memory_gib"])
    server, thread, sock = service(worker, role)
    try:
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/generate"
        with requests.Session() as client:
            client.trust_env = False
            for n in [90, 180]:
                for q, text in prompts.items():
                    if q not in ("P4", "P5", "L4", "L5"):
                        continue
                    for arm in ["Ref", "V0", "Z", "Cos", "Drop1", "No18", "NoDC"]:
                        if n == 180 and arm == "NoDC":
                            continue
                        for j, seed in enumerate(seeds):
                            pid = floor[j % 2] if q.startswith("F") else "N01"
                            x = hist[pid]
                            case = name(arm, q, n, seed)
                            f = D / "mechanism_raw" / (case + ".npy")
                            tf = D / "mechanism_tele" / (case + ".json")
                            if f.exists() and tf.exists():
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
                            ctl = dict(
                                case=case,
                                arm=arm,
                                strength=1.0,
                                prefix=pid,
                                seed=seed,
                                n=n,
                                text=text,
                                q=q,
                            )
                            write(D / "control.json", ctl)
                            resp = client.post(url, json=packet, timeout=120)
                            assert (
                                resp.status_code == 200
                                and resp.headers.get("X-Motion-Cache") == "BYPASS"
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
                            if j == 0 and arm == "Ref":
                                print(
                                    "probe",
                                    q,
                                    n,
                                    *[
                                        round(tel[k], 4)
                                        for k in [
                                            "max_sim",
                                            "weighted_sim",
                                            "trust",
                                            "w_R",
                                            "w_L",
                                            "dc_R",
                                        ]
                                    ],
                                    tel["top3"][0]["text"],
                                )
                            if arm == "Ref":
                                orig = np.load(
                                    D / "raw" / (name("C", q, n, seed) + ".npy"), allow_pickle=True
                                ).item()
                                err = float(
                                    np.linalg.norm(orig["motion"] - d["motion"], axis=2).max()
                                    * 1000.0
                                )
                                assert err < 0.1, ("Reference drift (mm)", err)
                                tel["reference_error_mm"] = err
                            tel["sha256"] = hashlib.sha256(resp.content).hexdigest()
                            write(tf, tel)
                            with f.open("xb") as fp:
                                fp.write(resp.content)
                        print(time.strftime("%T"), q, arm, n)
            print("ALL COMPLETE")
    finally:
        server.should_exit = True
        thread.join(12)
        sock.close()
finally:
    worker.close()
