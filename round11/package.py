"""One portable HTML per review. No fetch, file-server, codec, or network dependency."""
import argparse
import base64
import json
from pathlib import Path
import re
import subprocess

from round1.codec import check, sha256
from round3.protocol import load_json, write
from round5.clean import digest
from .paths import root, code


def safe(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")


def shortlist(rows):
    # Two per family, one of each duration. Selection key is the anonymous
    # shuffled position only. Never choose based on movement or model.
    seen = set()
    quick = []
    for r in rows:
        tag = r["title"], r["frames"]
        if tag not in seen:
            seen.add(tag)
            quick.append(r)
    check(len(quick) == 24, "missing family or duration")
    return quick


def assemble(blind, verify, decode=False):
    from round8.projections import STRIDE
    folder = "blind" if blind else "review"
    base = root()/folder
    m = load_json(base/"manifest.json")
    check(m["source"] == digest(m["clips"]) and m["code"] == code("films"), "stale render")
    template = Path(__file__).with_name("viewer.html")
    body = template.read_text()
    check(body.count("__PACKAGE__") == 1 and "fetch(" not in body, "not a portable viewer")
    keys, all_rows = [], []
    for record in m["clips"]:
        key = record["key"]
        check(re.fullmatch(r"\d{1,3}|[PQ]|[RFC][AB]", key) and key not in keys, "invalid public ID")
        keys.append(key)
        frames = base/"frames"/(key+".bin")
        video = base/"videos"/(key+".mp4")
        check(sha256(frames) == record["track"] and sha256(video) == record["video"]
              and frames.stat().st_size == STRIDE*record["frames"]*(2 if blind else 8), "media changed")
        if decode:
            subprocess.run(["ffmpeg","-v","error","-xerror","-threads","1","-nostdin","-i",str(video),
                            "-map","0:v:0","-f","null","-"],check=True)
        public = {k: record[k] for k in ("key","line","title","hint","scale","frames","joins")}
        if not blind:
            public.update(markers=record["markers"], curves=record["curves"])
            check(len(public["markers"]) == len(public["curves"]) == 8 and all(
                len(steps) == len(public["joins"]) and all(len(v)==23 for v in steps)
                and max(max(v) for v in steps)==marker[1] for steps,marker in
                zip(public["curves"],public["markers"])), "changed speed trace")
        else:
            check(record["key"].isdigit() and all(k not in record for k in
                    ("roles","seed","ids","right","markers","curves","case","prefix","version")),
                  "accidental unblinding")
        public["bin"] = base64.b64encode(frames.read_bytes()).decode("ascii")
        all_rows.append(public)
    check(len(keys) in ((192,) if blind else (31,32)), "incomplete review")
    pages = [("Round11_Blind.html", "日常动作 · 匿名对照", all_rows),
             ("Round11_Blind_Quick.html", "日常动作 · 匿名速览", shortlist(all_rows))] if blind else [
             ("Round11_Review.html", "起势与动作复查 · R8 至 R11", all_rows)]
    hashes = {}
    for file, title, rows in pages:
        obj = dict(code=m["source"], folder=folder, blind=blind, clips=rows, ids=keys)
        dst = root()/file
        out = body.replace("__TITLE__", title).replace("__PACKAGE__", safe(obj))
        if verify:
            check(dst.read_text() == out, "HTML mismatch")
        else:
            check(not dst.exists(), "existing viewer")
            dst.write_text(out)
        hashes[file] = sha256(dst)
        print("HTML", file, len(rows), dst.stat().st_size, flush=True)
    stamp = dict(files=hashes, template=sha256(template), renderer=sha256(base/"manifest.json"),
                 program=code("package"))
    lock = base/"pages.json"
    if verify:
        check(load_json(lock) == stamp, "viewer lock changed")
    else:
        write(lock, stamp)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--blind", action="store_true")
    p.add_argument("--decode", action="store_true")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    assemble(a.blind, a.verify, a.decode)
