"""Check the approved R13 research baseline without importing model code or running inference."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ORIGINAL = Path("/home/cxm2/data")
LOCK_SHA = "52195a7e905c2c95d33c69e4dc251081ac32e01c4de819c2e25fd07be5faa6c0"
SOURCE = ["round1", *("round"+str(i) for i in range(3, 14)), "serve"]
EXTRA = ["round14", "docs/round13.md", "docs/round14.md"]
ARCHIVE = ["serve", "model", "diffusion", "utils", "data_loaders"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def file_hash(path):
    require(path.is_file(), f"not a regular file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verified_bytes(path, expected):
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"changed manifest: {path}")
    return data


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", "-C", str(REPO), *args])


def tracked(commit, scopes, base):
    """Check bytes against the pinned commit even if the index marks a file unchanged."""
    count = 0
    items = git("ls-tree", "-rz", commit, "--", *scopes)
    for line in items.rstrip(b"\0").split(b"\0"):
        meta, name = line.split(b"\t", 1)
        name = name.decode("utf8")
        if name.startswith("tests/") and not name.startswith(("tests/test_round13", "tests/test_round14")):
            continue
        path = base/name
        require(not path.is_symlink() and path.is_file(), f"missing source: {name}")
        b = path.read_bytes()
        blob = hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
        require(blob == meta.split()[-1].decode("ascii"), f"source differs: {path}")
        count += 1
    require(count > 0, "empty code tree")
    return count


def check_added_sources(base, directories, approved):
    # A new module can shadow a pinned import even if none of the original files changed.
    for directory in directories:
        for path in (base/directory).rglob("*"):
            if path.suffix in {".py", ".pyi", ".so", ".pyd", ".sh", ".js", ".html"}:
                require(path.relative_to(base).as_posix() in approved, f"unexpected source: {path}")


def verify_code(lock):
    versions = lock["commits"]
    for key in ("r13", "r14"):
        tree = git("rev-parse", versions[key]+"^{tree}").decode().strip()
        require(tree == lock["trees"][key], f"wrong {key} tree")
    require(not git("diff", "--name-only", "--no-ext-diff", versions["r13"], versions["r14"],
                    "--", *SOURCE), "R14 differs from the approved R13 inference code")
    n = tracked(versions["r14"], [*SOURCE, *EXTRA, "tests"], REPO)
    roots = [*SOURCE, "round14"]
    approved = git("ls-tree", "-rz", "--name-only", versions["r14"], "--", *roots)
    check_added_sources(REPO, roots, set(approved.decode("utf8").split("\0")))
    print("CODE_OK", n, versions["r13"], versions["r14"])


def entries(data, count):
    result = {}
    for line in data.decode("utf8").splitlines():
        match = re.fullmatch(r"([a-f0-9]{64})  (.+)", line)
        require(match, "malformed sha256sum line")
        digest, name = match.groups()
        require(name not in result and Path(name).as_posix() == name and ".." not in Path(name).parts,
                f"unsafe or duplicate entry: {name}")
        result[name] = digest
    require(len(result) == count and count > 0, f"expected {count} files, saw {len(result)}")
    return result


def verify_list(path, pin, base, *, relocate=None, original=None):
    """Only authenticated historic manifests may refer to the original data root."""
    rows = entries(verified_bytes(path, pin["sha256"]), pin["count"])
    for name, expected in rows.items():
        token = Path(name)
        if token.is_absolute():
            require(relocate is not None and token.is_relative_to(ORIGINAL), "unexpected absolute entry")
            target = relocate/token.relative_to(ORIGINAL)
        else:
            target = base/token
        require(file_hash(target) == expected, f"changed file: {target}")
        if original is not None:
            require(not target.is_symlink() and not target.samefile(original/token),
                    f"backup must be independent: {target}")
    return rows


def outputs(lock, data):
    home = data/"motion-gen/outputs"
    return home/lock["bundle"], {k: home/v["name"] for k, v in lock["releases"].items()}


def verify_models(lock, data):
    vault, folders = outputs(lock, data)
    for name, sha in lock["archives"].items():
        require(file_hash(vault/name) == sha, f"archive differs: {name}")
    files = lock["manifests"]
    weights = verify_list(vault/"weights.sha256", files["weights"], data)
    verify_list(vault/"weights.sha256", files["weights"], vault/"weights", original=data)
    require(weights["motion-gen/vendor/hymotion_assets/HY-Motion-1.0-Lite/latest.ckpt"] == lock["lite"],
            "wrong Lite parent")
    for name, item in lock["variants"].items():
        seed = str(item["seed"])
        adapter = folders["r10"]/"core"/seed/"c720.npz"
        palm = data/"motion-gen/outputs/round6_issue10_20261213"/seed/"contact_4000.npz"
        for p, key in [(adapter, "adapter"), (palm, "r6")]:
            require(weights[p.relative_to(data).as_posix()] == item[key], f"wrong {name} {key}")
    print("WEIGHTS_OK", len(weights), "live + independent copy", "recommended", lock["default"])

def read_json(path):
    return json.loads(path.read_bytes())


def verify_evidence(lock, data):
    vault, dirs = outputs(lock, data)
    manifests = lock["manifests"]
    paths = verify_list(vault/"runtime.sha256", manifests["runtime"], data)
    check_added_sources(data, ["HY-Motion-1.0/hymotion", "HY-Motion-1.0/ssae"], set(paths))
    base, = [data/Path(k).parent for k in paths if Path(k).name == "commit"]
    code = lock["commits"]
    require((base/"commit").read_text().strip() == code["archive"], "wrong service archive")
    archived = git("ls-tree", "-rz", "--name-only", code["archive"], "--", *ARCHIVE)
    check_added_sources(base/"code", ARCHIVE, set(archived.decode("utf8").split("\0")))
    # 72 Python files and the two original server launch scripts. Never execute them.
    require(tracked(code["archive"], ARCHIVE, base/"code") == 74, "service file count")
    verify_list(vault/"text.sha256", manifests["text"], data)
    print("RUNTIME_OK", len(paths), "text files", manifests["text"]["count"])
    count = 0
    for key, spec in lock["releases"].items():
        folder = dirs[key]
        index = verify_list(folder/"release.sha256", spec, folder if key == "r14" else REPO,
                            relocate=None if key == "r14" else data)
        print("RELEASE_OK", key, len(index))
        count += len(index)
    r13, r14 = dirs["r13"], dirs["r14"]
    fast = json.loads(verified_bytes(r13/"fast/manifest.json", lock["r13_fast"]))
    require(fast["release"] == lock["releases"]["r13"]["sha256"] and
            fast["tool"] == file_hash(REPO/"round13/fast_view.py") and len(fast["pages"]) == 19,
            "fast page binding")
    for name, item in fast["pages"].items():
        require(Path(name).name == name and file_hash(r13/"fast"/name) == item["page"]
                and file_hash(r13/name) == item["source"], f"viewer changed: {name}")
    for name, key in [("Round14_Natural_Demo.html", "r14_page"), ("round14_cases.csv", "r14_csv")]:
        require(file_hash(r14/name) == lock[key], f"changed {name}")
    plan = json.loads(verified_bytes(r14/"plan.json", lock["r14_plan"]))
    require(plan["base"] == code["r13"] and plan["training_steps"] == 0 and
            plan["release"] == fast["release"] and len(plan["rows"]) == 80, "different R14 design")
    check_records(lock, dirs)
    print("BASELINE_OK", lock["version"], "release entries", count, "fast pages", len(fast["pages"]))


def check_records(lock, dirs):
    """Read the sealed results. No motion decoding, inference, fitting or rescoring."""
    r13, r14 = dirs["r13"], dirs["r14"]
    results = read_json(r13/"summary.json")["roles"]
    restart = read_json(r13/"restart.json")
    pick = read_json(dirs["r10"]/"selection.json")
    selected = dirs["r11"]/"selection.json"
    prior = read_json(selected)
    require(pick["stage"] == lock["profile"]["adapter"] and prior["stage"] == lock["profile"]["selection"]
            and prior["previous"] == file_hash(dirs["r10"]/"selection.json"), "selection differs")
    for name, arm in lock["variants"].items():
        seed, expected = str(arm["seed"]), arm["adapter"]
        role = "r13_"+seed
        identity = read_json(r13/"http"/role/"identity.json")
        control = read_json(dirs["r12"]/"http"/("r6_"+seed)/"identity.json")
        require(prior["models"][seed] == pick["models"][seed] == identity["adapter"] == expected
                and identity["role"] == role and identity["selection"] == file_hash(selected)
                and identity["slots"] == lock["profile"]["slots"] and identity["training_steps"] == 0
                and identity["base"] == lock["commits"]["archive"] and control["adapter"] == arm["r6"]
                and read_json(r14/role/"context.json")["inherited"] == identity, f"{name} binding")
        bypass = read_json(r13/"bypass"/seed/"summary.json")
        require(bypass["model"] == expected and bypass["n"] == bypass["equal"] == 160 and
                bypass["delta"] == 0 and restart[role]["equal"] == 80, f"{name} controls")
        stats = results[role]
        require(stats["all"]["n"] == stats["all"]["safe"] == 1856 and
                not any(stats["all"]["warning"].values()) and
                stats["chains"]["cycle"]["clean"] == [arm["stress"], 128], f"{name} stress")
        core = read_json(r13/("floor_"+role+".json"))["groups"]["core"]
        require(core["n"] == 2016 and core["wins"] == core["losses"] == 0 and
                core["before"]["ok"] == core["after"]["ok"] == arm["legacy"], f"{name} legacy")
        demo = read_json(r14/role/"scores.json")["chains"]
        cycles = [r for r in demo.values() if r["label"] == "cycle"]
        require(len(demo) == 32 and len(cycles) == 16 and all(r["technical"] for r in demo.values())
                and all(r["clean"] for r in cycles) and sum(r["grounded"] for r in cycles) == 14,
                f"{name} demo")
        print("RECORDS_OK", name, seed, "R13", arm["stress"], "/128", "R14 16/16", "near 14/16")


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--scope", choices=("code", "weights", "full"), default="full")
    args.add_argument("--data-root", type=Path, default=ORIGINAL)
    opts = args.parse_args()
    lock = json.loads(verified_bytes(HERE/"lock.json", LOCK_SHA))
    verify_code(lock)
    if opts.scope != "code":
        verify_models(lock, opts.data_root.resolve(strict=True))
    if opts.scope == "full":
        verify_evidence(lock, opts.data_root.resolve(strict=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"BASELINE_FAILED: {error}")
