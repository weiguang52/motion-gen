"""Purely offline reader. Display bytes from R12/R13, split in 32 KiB script nodes."""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np

from round1.codec import check, sha256
from round3.protocol import load_json
from round5.clean import digest
from round12.movies import bounds
from round12.plan import CN, RUBRIC
from round12.tracks import series, STRIDE
from round13.fast_view import SIZE
from .replay import ROLES, load, verified

NAME = "Round14_Natural_Demo.html"


def pack(data):
    """Lossless deltas with a little-endian change bitmap, constant number of rows."""
    x = np.frombuffer(data, dtype="u1").reshape(-1, STRIDE)
    delta = np.diff(x, axis=0, prepend=np.zeros_like(x[:1]))
    mask = delta != 0
    buf = np.packbits(mask, bitorder="little").tobytes()+delta[mask].tobytes()
    size = (mask.size+7)//8
    change = np.unpackbits(np.frombuffer(buf[:size], "u1"), bitorder="little", count=mask.size)
    recovered = np.zeros_like(x)
    recovered.ravel()[change.astype(bool)] = np.frombuffer(buf[size:], "u1")
    check(recovered.cumsum(0, dtype="u1").tobytes() == data, "projection compression drift")
    return base64.b64encode(buf).decode("ascii")


def split(kind, data):
    check(data and "<" not in data and data.isascii(), "invalid script content")
    return "".join(f'<script class="{kind}" type="application/octet-stream">'+data[i:i+SIZE]+"</script>"
                   for i in range(0, len(data), SIZE))


def brief(c):
    items = c["items"]
    return dict(ok=c["task"], structure=c["structure"], safe=c["safe"], ground=c["grounded"],
                detail=all(t["detail"] is not False for t in items),
                low=[round(min(v["contact"][k+"_m"] for v in items)*100, 2) for k in ("hands", "feet")],
                peak=round(max(v["peak_seam_dps"] for v in items), 1),
                steps=[[t["task"], t["contact"]["near"], t["detail"], t["structure"],
                        round(t["joint_m"]*100, 2)] for t in items])


def export(p, plan):
    summaries = []
    for role in ROLES:
        out, _ = verified(role, plan)
        obj = load_json(out/"scores.json")
        check(obj["source"] == sha256(out/"responses.json") and obj["design"] == digest(plan),
              "unbound audit")
        summaries.append(obj["chains"])
    groups = series(plan["rows"])
    cases, blocks = [], []
    for key, seq in groups.items():
        both = [a[key] for a in summaries]
        frames = 20+sum(t["n"] for t in seq)
        raw = []
        for role, c in zip(ROLES, both):
            f = p/role/"preview"/(key+".bin")
            data = f.read_bytes()
            check(c["frames"] == frames and len(data) == frames*STRIDE and
                  hashlib.sha256(data).hexdigest() == c["sha"], "corrupt movie")
            raw.append(data)
        buf = b"".join(raw)
        pixels = np.frombuffer(buf, "u1").reshape(2, frames, STRIDE)
        check(np.array_equal(pixels[0,:20], pixels[1,:20]), "different inputs")
        dots = pixels[:,:,:144].view("<i2").reshape(2, frames, 24, 3)/1000.
        levels = pixels[:,:,144:148].view("<i2")/10000.
        scenes = [dict(cn=CN[t["action"]], text=t["text"], n=t["n"],
                       rule=RUBRIC.get(t["action"]), phase=t["phase"]) for t in seq]
        cases.append(dict(key=key, pid=seq[0]["prefix"], scenes=scenes, frames=frames,
                          label=both[0]["label"], box=bounds(dots, levels),
                          results=list(map(brief, both)), hash=hashlib.sha256(buf).hexdigest()))
        blocks.append(split("d"+key, pack(buf)))
    inputs = {k: [v["seed"], v["floor_cm"], v["after"]["roll"], v["after"]["hi"],
                  v["after"]["pitch"], v["patches_cm"]] for k, v in plan["inputs"].items()}
    header = json.dumps(dict(inputs=inputs, cases=cases), ensure_ascii=True,
                        allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    folder = Path(__file__).resolve().parent
    template = (folder/"demo.html").read_text(encoding="utf8")
    old = (folder.parent/"round13"/"viewer.html").read_text(encoding="utf8")
    actor = old[old.index("function actor(i,f){"):old.index("function draw(frame){")]
    check("view.getUint16(b+342" in actor and "fetch(" not in actor, "unexpected R13 drawing code")
    for k, content in [("@@DRAW@@", actor), ("@@DATA@@", split("index14", header)+"".join(blocks))]:
        check(template.count(k) == 1, "template")
        template = template.replace(k, content)
    return template.encode("utf8")


if __name__ == "__main__":
    folder, design, _ = load()
    data = export(folder, design)
    path = folder/NAME
    if not path.exists():
        with path.open("xb") as stream:
            stream.write(data)
    check(path.read_bytes() == data, "existing report differs, preserve it")
    print(NAME, len(data), sha256(path))
