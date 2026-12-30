"""True per-arm legacy replay and latency. No instrumentation in the timed path."""

from common import *
import fcntl
import requests
import subprocess
from contextlib import contextmanager
from round1.codec import sha256, decode201
from round4.baselines import datasets
from round4.evidence import score as original
from round5.loopback import connection, request, service, verify_archive
from round5.recheck import from_npy
from round5.rig import rebase
from round9.bridge import fingerprint
from round11.binding import lock
from round11.packing import COMPUTE
from round12.histories import read, rigs
from round12.plan import load as locked
from round12.metrics import evaluate
from round13.client import labels
from round14.replay import load as natural
from score_base import physical, csvout

role = "r13_20261213"
src = Path(os.environ["ORIG"]) / "code"
assert verify_archive(src) == 72 and COMPUTE == 200
assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
sys.path.insert(0, str(src))
import serve.hymotion_backend
import serve.generate_server

study, display = rigs()
meta = lock()
assert meta["stage"] == "b18"
adapter = meta["models"]["20261213"]
plan = locked()
past = read()[1]
native_plan, starts = natural()[1:]
floor, origins = datasets()
prior = [r for r in floor["primary"] if r["prefix_id"]]
assert [len(x) for x in (plan["traffic"], plan["rows"], native_plan["rows"], prior)] == [
    80,
    1856,
    80,
    600,
]


@contextmanager
def private(arm, folder):
    os.environ.pop("R13_TRACE", None)
    os.environ["WAVE_TEST_MODE"] = arm
    assert os.environ.get("R8_FUSE", "0") != "1"
    assert (
        int(
            subprocess.check_output(
                "nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits".split()
            )
        )
        > 19200
    )
    entry = (Path(os.environ["M"]) / "round13/entry.py") if arm == "C" else D / "entry.py"
    print("startup", arm, folder, entry)
    w, hi = connection(role, folder, src, True, entry=entry, scratch=D / "tmp")
    try:
        assert "4090" in hi["device"] and hi["profile_launches"] == 16 and len(hi["probes"]) == 7
        write(folder / "hello.json", hi)
        server, thread, sock = service(w, role)
        try:
            url = "http://127.0.0.1:" + str(sock.getsockname()[1]) + "/generate"
            with requests.Session() as client:
                client.trust_env = False
                yield client, url
        finally:
            server.should_exit = True
            thread.join(12)
            sock.close()
    finally:
        w.close()


def timing(conn, arm, folder):
    reps = []
    samples = {k: {"hy": v} for k, v in past.items()}
    samples["N01"] = {"hy": starts["N01"]}
    for j, n in enumerate((90, 180) * 3):
        request(
            *conn,
            dict(
                prefix="S01",
                text="A person lifts one forearm and gently moves the wrist in a circle.",
                seed=901 + j,
                num_frames=n,
            ),
            samples,
            role,
            j > 0
        )
    agenda = [("stock", i, row) for i, row in enumerate(plan["traffic"])]
    ids = "P4 P5 L4 L5 CR CL DR DL SR SL P2 L2 BR BL HR HL".split()
    for i, q in enumerate(ids):
        agenda.append(
            ("focus", q, dict(prefix="N01", text=prompts[q], num_frames=(90, 180)[i % 2], seed=seeds[0]))
        )
    with (folder / "timing.jsonl").open("x") as f:
        for group, i, row in agenda:
            pair = [request(*conn, row, samples, role, hit) for hit in (False, True)]
            assert pair[0]["motion_hash"] == pair[1]["motion_hash"]
            for z in pair:
                m = z["meta"]
                assert m["history_origin"] and m["adapter"] == adapter and not m["response_cache"]
                record = dict(
                    arm=arm,
                    group=group,
                    i=i,
                    frames=z["frames"],
                    seed=z["seed"],
                    hot=int(z["hit"]),
                    ms=z["ms"],
                    forward_ms=m["inference_s"] * 1000,
                    worker_ms=m["worker_total_s"] * 1000,
                    launches=m["graph_replays"],
                    slots=COMPUTE,
                    hash=z["motion_hash"],
                )
                f.write(json.dumps(record, allow_nan=False) + "\n")
                reps.append(record)
    assert len(reps) == 192
    print("timed", arm, len(reps), np.round(np.percentile([z["ms"] for z in reps], [50, 95]), 2))


def rows():
    for group, seq, source in [
        ("standing", plan["rows"], past),
        ("natural", native_plan["rows"], starts),
    ]:
        for row in seq:
            yield group, row, source[row["prefix"]], None
    for item in prior:
        p = item["prefix_id"]
        row = dict(
            case_id=item["case_id"],
            chain=item["case_id"],
            turn=1,
            n=item["future_frames"],
            phase=item["condition"],
            action=item["action"],
            text=item["prompt"],
            seed=item["seed"],
            prefix=p,
        )
        yield "floor", row, origins[p]["hy"], item


def legacy(conn, arm, dest):
    dest.mkdir(exist_ok=True)
    files = dest / "motions"
    files.mkdir(exist_ok=True)
    previous, last, indices = None, None, []
    for i, (group, row, origin, old_row) in enumerate(rows()):
        if row["turn"] == 1:
            source = origin
        else:
            assert last == (group, row["chain"], row["turn"] - 1)
            source = previous
        last = (group, row["chain"], row["turn"])
        p = row["prefix"]
        case = group + "_" + row["case_id"]
        assert Path(case).name == case and case.isascii()
        f = files / (case + ".npz")
        md = files / (case + ".json")
        if f.is_file() and md.is_file():
            rec = json.loads(md.read_text())
            assert (
                rec["arm"] == arm and rec["source"] == fingerprint(source) and rec["sha256"] == sha256(f)
            )
            with np.load(f, allow_pickle=False) as g:
                previous = g["next_history"].copy()
            assert rec["out"] == fingerprint(previous)
            indices.append(rec)
            continue
        pkt = dict(prefix=p, text=row["text"], num_frames=row["n"], seed=row["seed"])
        d = request(*conn, pkt, {p: {"hy": source}}, role, None, capture=True)
        assert d["text"] == [[pkt["text"]]]
        m = d["segment_meta"][0]
        assert (
            m["adapter"] == adapter
            and not m["response_cache"]
            and m["history_origin"]
            and m["seed"] == row["seed"]
        )
        route = labels(row["text"], source, study)
        assert (m["support_from"], m["support_to"], m["transfer"]) == (
            route["state"],
            route["target"],
            route["direction"],
        )
        x, rig, normalized, err = from_npy(d, study)
        assert np.array_equal(display, rig)
        prev = rebase(source, study, display)[0]
        previous = normalized[-20:].copy()
        seq = np.concatenate((prev, x))
        safe, _, _ = physical(seq, display, m)
        if old_row is None:
            a = evaluate(seq, display, row)
            task = a["task"]
            structure = int(a["structure"])
            assert a["seam"] == (safe["seam_fail"] == 0)
            assert abs(max(a["shoulder"]["join"], a["shoulder"]["peak"]) - safe["shoulder_deg_s"]) < 0.002
            full = a.get("complete")
        else:
            a = original(seq, old_row, display)
            task = a["continuous_success"]
            structure = int(a["seam_ok"] and (a["floor"] if row["phase"] != "rise" else a["success"]))
            full = None
        with f.open("wb") as fp:
            np.savez(fp, prior=prev, motion=x, next_history=previous)
        rec = dict(
            arm=arm,
            group=group,
            case=case,
            chain=row["chain"],
            turn=row["turn"],
            phase=row["phase"],
            action=row["action"],
            frames=row["n"],
            seed=row["seed"],
            structure=structure,
            task="" if task is None else int(task),
            complete="" if full is None else int(full),
            **safe,
            fk_mm=round(1000 * err, 6),
            source=fingerprint(source),
            out=fingerprint(previous),
            motion=hashlib.sha256(d["motion"].tobytes()).hexdigest(),
            sha256=sha256(f)
        )
        write(md, rec)
        indices.append(rec)
        if (i + 1) % 100 == 0:
            print(time.strftime("%T"), arm, i + 1, group, flush=True)
    assert len(indices) == 2536 and len({r["case"] for r in indices}) == 2536
    csvout(dest / "legacy.csv", indices)
    print("legacy complete", arm, len(indices))


def run(arm, kind):
    assert arm in arms
    root = D / "regression" / arm
    root.mkdir(exist_ok=True, parents=True)
    out = root / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir()
    binding = dict(
        code={k: sha256(D / k) for k in ["entry.py", "policy.py", "legacy.py", "score_base.py"]},
        role=role,
        arm=arm,
        adapter=adapter,
        protocol=plan["sha256"],
    )
    if (root / "execution.json").is_file():
        assert json.loads((root / "execution.json").read_text()) == binding
    else:
        write(root / "execution.json", binding)
    with private(arm, out) as conn:
        timing(conn, arm, out)
        if kind == "all":
            legacy(conn, arm, root)
    write(
        out / "complete.json",
        dict(
            kind=kind,
            arm=arm,
            launches=16,
            timing=sha256(out / "timing.jsonl"),
            startup=sha256(out / "hello.json"),
        ),
    )
    print("complete", arm, kind)


if __name__ == "__main__":
    guard = (D / "run.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert sys.argv[1] in ("all", "timing")
    for a in sys.argv[2:] or arms:
        run(a, sys.argv[1])
