"""CPU fixtures for the natural-start demo. No worker, GPU or model weights required."""
import base64
from collections import Counter
import unittest

import numpy as np

from round12.plan import SIT, OOD
from round12.tracks import series
from round14.freeze import CHOSEN, align, design, eligible
from round14.publish import SIZE, STRIDE, pack, split


class NaturalTest(unittest.TestCase):
    def test_quiet_gates(self):
        good = dict(roll=1, pitch=5, hip_roll=1, hip_pitch=2, shoulder=1, com=1, foot_drift=.4,
                    drop=49, reach=14, span=.4, v=3, wrist=2, arm_drift=.9, width=25, max_width=26)
        self.assertTrue(eligible(good))
        for k, value in dict(roll=4, pitch=11, hip_roll=4, hip_pitch=10, drop=32, reach=22,
                             foot_drift=.8, span=.7, v=8, wrist=7, arm_drift=2, width=-1,
                             max_width=52).items():
            with self.subTest(k=k):
                self.assertFalse(eligible(dict(good, **{k: value})))
        self.assertFalse(eligible(None))

    def test_rigid_only(self):
        raw = np.random.default_rng(2).uniform(-1, 1, (20, 201)).astype("f4")
        before = raw.copy()
        x, offset = align(raw, -1.56)
        self.assertFalse(np.shares_memory(x, raw))
        np.testing.assert_array_equal(raw, before)
        np.testing.assert_array_equal(x[:, 2:], raw[:, 2:])
        np.testing.assert_array_equal(x[:, 0], raw[:, 0])
        np.testing.assert_allclose((x[:, 1]-raw[:, 1])*100, 1.6, atol=1.e-5)
        self.assertAlmostEqual(offset, 1.6)
        with self.assertRaises(ValueError):
            align(raw, -5.)

    def test_timeline(self):
        rows = design()
        chains = series(rows)
        self.assertEqual(len(rows), 80)
        self.assertEqual(len(chains), 32)
        self.assertEqual(len(set(CHOSEN)), 4)
        self.assertEqual(sum(20+sum(r["n"] for r in s) for s in chains.values()), 11440)
        self.assertEqual(Counter(r["phase"] for r in rows),
                         dict(single=8, multi=24, down=16, seated=16, up=16))
        for seq in chains.values():
            self.assertEqual(len({r["prefix"] for r in seq}), 1)
            self.assertEqual([r["turn"] for r in seq], list(range(1, len(seq)+1)))
            if seq[0]["phase"] == "down":
                self.assertEqual([r["phase"] for r in seq], ["down", "seated", "up"])
                self.assertEqual(len({r["n"] for r in seq}), 1)
                self.assertNotIn(seq[1]["action"], OOD)
                self.assertNotIn("seated", seq[1]["text"])

    def test_paired_duration_and_wording(self):
        downs = [r for r in design() if r["phase"] == "down"]
        self.assertEqual(Counter((r["text"], r["n"]) for r in downs),
                         {(s, n): 2 for s in SIT for n in [90, 180]})
        for p in {r["prefix"] for r in downs}:
            pair = [r for r in downs if r["prefix"] == p]
            self.assertEqual(len({r["seed"] for r in pair}), 1)
            self.assertEqual(len({r["text"] for r in pair}), 2)
        for tag in ["multi", "single"]:
            r = [s for s in design() if s["phase"] == tag]
            self.assertEqual(sum(s["action"] in OOD for s in r), len(r)//2)

    def test_browser_bitmap(self):
        for buf in [bytes(STRIDE*3), (b"\xff"*STRIDE+bytes(STRIDE))*3,
                    np.random.default_rng(11).bytes(STRIDE*29)]:
            encoded = base64.b64decode(pack(buf))
            pos = (len(buf)+7)//8
            raw = bytearray(len(buf))
            for i in range(len(buf)):
                value = raw[i-STRIDE] if i >= STRIDE else 0
                if encoded[i//8] & (1 << (i%8)):
                    value += encoded[pos]
                    pos += 1
                raw[i] = value%256
            self.assertEqual(raw, buf)
            self.assertEqual(pos, len(encoded))

    def test_split_limits(self):
        for n in (1, SIZE-1, SIZE, SIZE+1, SIZE*3+7):
            html = split("sample", "a"*n)
            chunks = [x.split(">", 1)[1].split("<", 1)[0] for x in html.split("<script ")[1:]]
            self.assertEqual("".join(chunks), "a"*n)
            self.assertLessEqual(max(map(len, chunks)), SIZE)
        with self.assertRaises(ValueError):
            split("sample", "</script>")
