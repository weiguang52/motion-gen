"""R13 projection into the fixed, uncorrected dual-view stream used by R12."""
import argparse
from time import monotonic

from round1.codec import check, sha256
from round3.protocol import load_json
from round7.video import limbs
from round12.metrics import held
from round12.plan import load
from round12.tracks import series, assemble, encode
from .paths import ROLES, root, code, record, prior
from .audit import verified

ORDER = tuple(x for r in ROLES for x in (r.replace("r13_", "r11_"), r))


def source(role):
    check(role in ORDER, "bad clip identity")
    return (root() if role in ROLES else prior())/"tracks"/role


def task(role, verify=False, pilot=False):
    out, evidence = verified(role)
    rows = load()["rows"]
    dest = root()/"examples"/role if pilot else source(role)
    dest.mkdir(exist_ok=True, parents=True)
    sfile = root()/("scores_"+role+".json")
    scores = load_json(sfile)["rows"]
    parts = limbs()
    results, controls = {}, {}
    start = monotonic()
    for chain, group in series(rows).items():
        if pilot and not (chain.startswith(("U01_", "M01_", "C01_"))):
            continue
        x, rest = assemble(out, evidence["rows"], group)
        v, levels, w = encode(x, rest, parts)
        start_frame = 20
        for r in group:
            key = r["case_id"]
            end = start_frame+r["n"]
            a = scores[key]["native"]
            sub = v[start_frame:end, 344]
            # Cross join involves the same rotations, not the same redundant XYZ rounding.
            check(abs(w[start_frame]-a["shoulder"]["join"]) < .001 and
                  abs(w[start_frame+1:end].max()-a["shoulder"]["peak"]) < .001,
                  "rendered shoulder drift")
            controls[key] = dict(lower_support=held((sub == 2) | (sub == 3), sub == 1),
                                 feet_m=float(levels[start_frame:end, 1].min()),
                                 hands_m=float(levels[start_frame:end, 0].min()))
            start_frame = end
        f = dest/(chain+".bin")
        if not f.exists() and not verify:
            with f.open("xb") as fp:
                fp.write(v.tobytes())
        check(f.read_bytes() == v.tobytes(), "projection drift")
        results[chain] = dict(sha=sha256(f), frames=len(v))
        if len(results) % 68 == 0:
            print("PROJECTED", role, len(results), round(monotonic()-start, 2), flush=True)
    check(len(results) == (68 if pilot else 1088), "missing clips")
    doc = dict(role=role, index=results, cases=controls, response=sha256(out/"responses.json"),
               method=code("tracks"), scores=sha256(sfile))
    record(dest/"index.json", doc, verify)
    print("TRACKS_OK", role, sum(t["frames"] for t in results.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role", choices=ROLES)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    task(a.role, a.verify, a.pilot)
