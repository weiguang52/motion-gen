"""Small offline fixtures only. No GPU, media or server dependencies."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from round13.fast_view import (CHUNK, END, JOIN, LOOKUP, REPORT, SIZE, SOURCE, VIEWS,
                               compact, report, run)


def viewer(data):
    return ('<a href="cases.csv">csv</a>' + SOURCE + data + END +
            "<script>const obj=JSON.parse(" + LOOKUP + ");link.href='videos/'+obj.file</script>")


STATS = '<a href="cases.csv"><a href="videos/clip.mp4"><a href="Round13_Notes.md">'


class FastViewTest(unittest.TestCase):
    def test_boundaries_and_unicode(self):
        for n in (5, SIZE-2, SIZE-1, SIZE, SIZE*3):
            s = json.dumps({'name':'地坐' * n, 'raw':'9AZc+8/='}, ensure_ascii=False)
            doc, identity = compact(viewer(s))
            pieces = [c.split(END, 1)[0] for c in doc.split(CHUNK)[1:]]
            self.assertTrue(all(0 < len(v) <= SIZE for v in pieces))
            self.assertEqual(''.join(pieces), s)
            self.assertEqual(identity, sha256(s.encode()).hexdigest())
            self.assertIn(JOIN, doc)
            self.assertIn(".href='../videos/'", doc)
            self.assertIn('href="../cases.csv"', doc)

    def test_report(self):
        s = report(STATS+'<a href="Round13_Review.html#case">')
        for path in ('../videos/clip.mp4','../Round13_Notes.md','../cases.csv','Round13_Review.html#case'):
            self.assertIn('href="'+path+'"', s)

    def test_unexpected_template_fails(self):
        for v in [viewer('<script>'), viewer('{}').replace(LOOKUP, 'missing'), viewer('{}')*2,
                  viewer('{}').replace('cases.csv', 'else.csv')]:
            with self.assertRaises(ValueError):
                compact(v)

    def test_sealed_roundtrip_and_tamper(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            items = []
            for name in (*VIEWS, REPORT):
                f = p/name
                f.write_bytes((STATS if name == REPORT else viewer('{}')).encode())
                items.append(sha256(f.read_bytes()).hexdigest()+'  '+str(f))
            (p/'release.sha256').write_text('\n'.join(items)+'\n')
            run(p, False)
            run(p, True)
            with self.assertRaises(FileExistsError):
                run(p, False)
            (p/'fast'/VIEWS[0]).write_bytes(b'changed')
            with self.assertRaises(ValueError):
                run(p, True)
            self.assertEqual((p/VIEWS[0]).read_text(), viewer('{}'))
