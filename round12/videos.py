"""Validate the full movie set, its inputs, sidecars and (optionally) every decoded frame."""
import argparse
from concurrent.futures import ProcessPoolExecutor

from round1.codec import check, sha256
from round3.protocol import load_json
from round11.films import verify_video
from .movies import families, shorts, read, WIDTH, HEIGHT
from .paths import root, code, record


def review(job):
    key, decode = job
    src = root()/"videos"
    file = src/(key+".mp4")
    proof = src/(key+".json")
    d = load_json(proof)
    raw, rows, _, hashes = read(key)
    n = 20+sum(r["n"] for r in rows)
    check(d["id"] == key and d["inputs"] == hashes and d["method"] == code("movies","tracks")
          and d["n"] == raw.shape[1] == n, "wrong video input")
    actual = verify_video(file,n,WIDTH,HEIGHT) if decode else sha256(file)
    check(actual == d["sha"] and not file.is_symlink(), "wrong movie")
    return key, dict(sha=actual, proof=sha256(proof), frames=n, size=file.stat().st_size)


def run(verify, decode):
    ids = shorts()+list(families())
    src = root()/"videos"
    check(len(ids)==len(set(ids))==1096 and {f.stem for f in src.glob("*.mp4")}==set(ids)
          and {f.stem for f in src.glob("*.json")}==set(ids), "movie directory coverage")
    results = {}
    with ProcessPoolExecutor(max_workers=2) as pool:
        for name,item in pool.map(review, [(k, decode) for k in ids]):
            results[name] = item
            if len(results)%100==0:
                print("INSPECTED",len(results),flush=True)
    frames = sum(v["frames"] for v in results.values())
    check(sum(results[k]["frames"] for k in families())==272320, "frame coverage")
    record(root()/"videos.json", dict(method=code("videos"), results=results,
           size=sum(v["size"] for v in results.values()), frames=frames), verify)
    print("MOVIES_OK",len(results),frames,"decoded" if decode else "checksum")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify", action="store_true")
    p.add_argument("--decode", action="store_true")
    a = p.parse_args()
    run(a.verify,a.decode)
