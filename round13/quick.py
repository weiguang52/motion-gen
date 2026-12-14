"""A small offline entry point for a mounted drive. Reuse verified tracks byte for byte."""
import argparse
import json

from round1.codec import check, sha256
from round3.protocol import load_json
from .paths import code, root, record
from .package import TEMPLATE

EXAMPLES = ("U14_00_1", "M14_3", "W1_01_0_0", "C14_0_1_3", "C02_1_0_0",
            "C10_0_0_2", "C01_1_1_0", "M05_0", "C09_0_1_0")


def run(verify):
    p = root()
    book = load_json(p/"volumes.json")
    focus = book["pages"]["重点"]
    source = p/focus["file"]
    check(sha256(source)==focus["sha"] and sha256(TEMPLATE)==book["template"], "stale viewer")
    raw = source.read_text(encoding="utf-8").split('<script id="data" type="application/json">',1)[1]
    deck = json.loads(raw.split("</script>",1)[0])
    index = {r["id"]:r for r in deck["cases"]}
    check(set(EXAMPLES)<=set(index) and len(EXAMPLES)==len(set(EXAMPLES)), "missing example")
    deck.update(volume="速览",cases=[index[k] for k in EXAMPLES],
                context="九组速览含原问题、改进和仍未通过的样本。可从下方进入完整重点页或 16 个分卷。")
    payload = json.dumps(deck,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    html = TEMPLATE.read_text(encoding="utf-8").replace("%%TITLE%%","九组速览").replace("%%DATA%%",payload)
    path = p/"Round13_Quick.html"
    if not verify:
        with path.open("x",encoding="utf-8") as f:
            f.write(html)
    check(path.read_text(encoding="utf-8")==html and path.stat().st_size<8*1024**2, "quick viewer drift")
    record(p/"quick.json",dict(sha=sha256(path),method=code("quick"),parent=focus["sha"],
           groups=list(EXAMPLES)),verify)
    print("QUICK_OK",len(EXAMPLES),path.stat().st_size)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    run(parser.parse_args().verify)
