"""CPU tests. Use synthetic predicates outside the measured cases as well."""

import unittest
from pathlib import Path
import numpy as np
import torch
from policy import (
    Index,
    split_phase,
    revise,
    window,
    explicit_axis,
    axis_conflicts,
    bilateral_conflicts,
    unilateral,
    heads,
    simple_heads,
    timed_modifier,
)


class Text(unittest.TestCase):
    def test_release(self):
        for s in (
            "A person traces an arc, then relaxes.",
            "A person lifts their arm and then puts it down.",
            "They draw a circle, finally returning to rest.",
            "A person reaches up, then lowers it.",
        ):
            with self.subTest(text=s):
                self.assertTrue(split_phase(s)[1])

    def test_no_release(self):
        for s in (
            "A person keeps moving continuously throughout the clip.",
            "They reach, then do not lower it.",
            "They never stop moving.",
            "They draw a circle, then turn around.",
            "They never lower it, then lower it.",
            "They lift a box, then return to standing.",
            "Reach up without lowering.",
            "A person raises and lowers both shoulders.",
            "They move and then lower it and continue.",
            "They hold it up, then raise it higher.",
            "A person lowers both arms.",
            "They lower the object, then start again.",
        ):
            with self.subTest(text=s):
                self.assertFalse(split_phase(s)[1])

    def test_axis(self):
        self.assertTrue(unilateral("a person reaches forward with the right arm"))
        self.assertFalse(unilateral("left and right hands"))
        self.assertFalse(unilateral("both arms move to the right"))
        self.assertEqual(explicit_axis("They raise an arm and move it forward, then relax."), "forward")
        self.assertIsNone(explicit_axis("They reach forward and trace a circle, then relax."))
        self.assertIsNone(explicit_axis("They do not move forward."))
        self.assertEqual(
            axis_conflicts(["They move left.", "They move their left arm."]).tolist(), [True, False]
        )
        self.assertEqual(bilateral_conflicts(["Both hands move.", "It drops."]).tolist(), [True, False])

    def test_predicates(self):
        c = [
            "A person traces an arc with the right hand.",
            "A person bends the right arm and traces an arc.",
            "A person traces an arc with their left hand.",
            "They trace an arc with the right hand.",
        ]
        idx = Index(c, [True, True, True, False])
        s = "A person lifts the right hand and traces an arc, then relaxes."
        self.assertEqual(idx.match(s).tolist(), [True, True, False, False])
        self.assertTrue(timed_modifier(s))
        self.assertIsNone(idx.match("A person lifts the right hand and never traces an arc."))
        self.assertIsNone(idx.match("A person lifts the right hand and decorates a wall."))
        self.assertEqual(simple_heads(c).tolist(), [True, False, True, True])

    def test_revise(self):
        w = torch.tensor([[0.67, 0.24, 0.09]])
        sim = torch.tensor([[0.83, 0.80, 0.82]])
        y, yes = revise(w, sim, torch.tensor([[False, True, True]]))
        self.assertTrue(yes.item())
        self.assertAlmostEqual(y.sum().item(), 1.0)
        self.assertEqual(y[0, 0], 0.0)
        for m in ([True, False, False], [False, False, False]):
            z, no = revise(w, sim, torch.tensor([m]))
            self.assertFalse(no.item())
            self.assertTrue(torch.equal(z, w))
        far = torch.tensor([[0.81, 0.6, 0.53]])
        self.assertTrue(torch.equal(revise(w, far, torch.tensor([[False, True, True]]))[0], w))

    def test_curve(self):
        for n in (75, 90, 180):
            x = window(n).ravel()
            self.assertTrue((np.diff(x) >= 0).all())
            self.assertEqual((x[0], x[n // 2], x[n - 1]), (0.0, 0.0, 1.0))
        for n in (0, 1, 181):
            with self.assertRaises(ValueError):
                window(n)

    def test_no_case_matching_in_sampler(self):
        import re

        p = Path(__file__).parent
        for f in ("entry.py", "policy.py"):
            self.assertNotRegex(
                (p / f).read_text().lower(), r"\b(?:wav(?:e|es|ing)|points?|pointing|p[1-5]|l[1-5])\b"
            )


if __name__ == "__main__":
    unittest.main()
