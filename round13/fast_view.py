"""Repack the sealed offline review pages for engines with slow large text nodes."""
import argparse
from hashlib import sha256 as digest
import json
from pathlib import Path

from round1.codec import check, sha256

SIZE = 32 * 1024
SOURCE = '<script id="data" type="application/json">'
CHUNK = '<script class="r13data" type="application/json">'
END = '</script>'
LOOKUP = 'document.getElementById("data").textContent'
JOIN = 'Array.from(document.querySelectorAll("script.r13data"),s=>s.textContent).join("")'
REPORT = 'Round13_Report.html'
VIEWS = ('Round13_Review.html', 'Round13_Quick.html',
         *(f'Round13_S{i:02d}.html' for i in range(1, 17)))


def change(text, old, new):
    check(text.count(old) == 1, "unexpected review template: " + old)
    return text.replace(old, new)


def parent_data(html):
    return change(html, 'href="cases.csv"', 'href="../cases.csv"')


def compact(html):
    """Bound the length of each script text node. No compression or resampling."""
    check(html.count(SOURCE) == 1 and CHUNK not in html, "unexpected source payload")
    head, body = html.split(SOURCE)
    payload, sep, tail = body.partition(END)
    check(sep and payload and '<' not in payload and '\r' not in payload, "unsafe script text")
    head = parent_data(head)
    tail = change(tail, LOOKUP, JOIN)
    tail = change(tail, ".href='videos/'", ".href='../videos/'")
    pieces = (CHUNK + payload[i:i+SIZE] + END for i in range(0, len(payload), SIZE))
    result = head + ''.join(pieces) + tail
    # Compare the exact original Unicode stream, including every embedded frame.
    recovered = ''.join(v.partition(END)[0] for v in result.split(CHUNK)[1:])
    check(recovered == payload, "data changed while splitting payload")
    return result, digest(payload.encode('utf-8')).hexdigest()


def report(html):
    html = parent_data(html)
    html = change(html, 'href="videos/', 'href="../videos/')
    return change(html, 'href="Round13_Notes.md"', 'href="../Round13_Notes.md"')


def run(base, verify):
    """Use a separate, write-once directory. Leave the release manifest intact."""
    release = base / 'release.sha256'
    dest = base / 'fast'
    check(not dest.is_symlink(), "expected a real fast directory")
    if verify:
        check(dest.is_dir(), "missing review folder")
    else:
        dest.mkdir(mode=0o700, exist_ok=False)
    hashes = {}
    for line in release.read_text().splitlines():
        expected, filename = line.split('  ', 1)
        path = Path(filename)
        if path.parent == base:
            hashes[path.name] = expected
    manifest = dict(release=sha256(release), tool=sha256(Path(__file__)), pages={})
    for name in (*VIEWS, REPORT):
        source = base / name
        raw = source.read_bytes()
        check(not source.is_symlink() and digest(raw).hexdigest() == hashes.get(name),
              "unverified original: " + name)
        txt = raw.decode('utf-8')
        if name == REPORT:
            page, payload = report(txt), None
        else:
            page, payload = compact(txt)
        encoded = page.encode('utf-8')
        target = dest / name
        if not verify:
            with target.open('xb') as f:
                f.write(encoded)
        actual = digest(encoded).hexdigest()
        check(not target.is_symlink() and sha256(target) == actual,
              "damaged fast view: " + name)
        manifest['pages'][name] = dict(source=hashes[name], page=actual, payload=payload)
    seal = dest / 'manifest.json'
    if not verify:
        with seal.open('x', encoding='utf-8') as f:
            json.dump(manifest, f, indent=2)
    check(not seal.is_symlink() and json.loads(seal.read_text()) == manifest, "changed fast manifest")
    print('FAST_OK', len(VIEWS), len(manifest['pages']), sha256(seal))


if __name__ == '__main__':
    from .paths import root
    parser = argparse.ArgumentParser()
    parser.add_argument('--verify', action='store_true')
    run(root(), parser.parse_args().verify)
