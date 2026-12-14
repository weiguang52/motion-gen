"""Cross-check offline cross-links, embedded frame streams and the tabular handoff."""
import base64
import csv
import json
import re
from html.parser import HTMLParser

from round1.codec import check, sha256
from round3.protocol import load_json
from round12.tracks import STRIDE
from .paths import root


class Destinations(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls, self.anchors = [], set()

    def handle_starttag(self, item, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.anchors.add(attrs["id"])
        for key in ("href", "src"):
            if key in attrs:
                self.urls.append(attrs[key])


def verify():
    p = root()
    volumes = load_json(p/"volumes.json")
    videos = load_json(p/"videos.json")["results"]
    report = load_json(p/"reports.json")
    for name, digest in report["files"].items():
        check(sha256(p/name)==digest, "report checksum")
    sources = {k:v["file"] for k,v in volumes["pages"].items()}
    all_cases = set()
    covered = set()
    focus = set()
    for group, proof in volumes["pages"].items():
        path = p/proof["file"]
        check(sha256(path)==proof["sha"], "page checksum")
        source = path.read_text(encoding="utf-8")
        match = re.search(r'<script id="data" type="application/json">(.*?)</script>',source, re.DOTALL)
        check(match and "%%DATA%%" not in source, "missing payload")
        deck = json.loads(match[1])
        check(deck["volume"]==group and deck["files"]==sources and
              [r["id"] for r in deck["cases"]]==proof["groups"], "incorrect links or list")
        links = Destinations()
        links.feed(source[:match.start()]+source[match.end():])
        for url in links.urls:
            check((url.startswith("#") and url[1:] in links.anchors) or
                  url in ("cases.csv","Round13_Report.html"), "external viewer dependency")
        for r in deck["cases"]:
            name = r["id"]
            target = p/"videos"/(name+".mp4")
            info = videos[name]
            n = 20+sum(q["n"] for q in r["parts"])
            check(r["frames"]==n==info["frames"] and
                  len(base64.b64decode(r["bin"],validate=True))==4*n*STRIDE,
                  "bad embedded timeline")
            check(target.is_file() and target.stat().st_size==info["size"], "missing film")
            check(len(set(panel["label"] for panel in r["panels"]))==4, "ambiguous comparison")
            if group=="重点":
                focus.add(name)
            else:
                check(r["prefix"]==group and name not in covered, "wrong history volume")
                covered.add(name)
            all_cases.add(name)
    check(all_cases==set(videos) and len(covered)==1088 and len(all_cases)==1096, "coverage")
    links = Destinations()
    links.feed((p/"Round13_Report.html").read_text(encoding="utf-8"))
    for link in links.urls:
        name, sep, fragment = link.partition("#")
        if not name:
            check(sep and fragment in links.anchors, "bad jump")
        else:
            path = (p/name).resolve()
            check(path.is_relative_to(p) and path.is_file(), "offsite or broken")
            if sep:
                check(name==sources["重点"] and fragment in focus, "broken detail link")
    with (p/"cases.csv").open(encoding="utf-8-sig",newline="") as stream:
        rows = [(r["role"],r["id"]) for r in csv.DictReader(stream)]
    check(len(rows)==len(set(rows))==11136, "repeated or missing row")
    print("OFFLINE_OK",len(sources),len(focus),len(all_cases),len(rows))


if __name__ == "__main__":
    verify()
