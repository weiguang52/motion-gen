"""Synthetic and schema regression tests for the standing replay. No model or dataset reads."""
from collections import Counter, defaultdict
from copy import deepcopy
import unittest

import numpy as np
import torch

from round1.codec import yaw_matrix
from round3.intent import CHANGE, EXPRESS, GENERIC
from round4.control import keep_history
from round7.field import parse
from round12.histories import select
from round12.intervene import check_trace, treatment
from round12.metrics import descent, stable, held, pose_target, chain_turn, risk
from round12.plan import COMMON, OOD, SIT, design, validate, traffic
from round12.surface import summary

PIDS = [f"S{i+1:02d}" for i in range(16)]


class PlanTest(unittest.TestCase):
    def test_subject_and_group(self):
        src = [dict(id=str(i), actor=str(i), group=str(i), base_train_actor=True,
                    family=str(i % 8), activity=("calm", "moving")[i % 2]) for i in range(16)]
        x = select(src)
        self.assertEqual(x, select(src[::-1]))
        self.assertEqual(len({r["group"] for r in x}), 16)
        src[3]["actor"] = src[1]["actor"]
        with self.assertRaises(ValueError):
            select(src)

    def test_protocol(self):
        rows = design(PIDS)
        self.assertEqual(len(rows), 1856)
        self.assertEqual(set(COMMON) & set(OOD), set())
        for r in rows:
            self.assertIn(r["prefix"], PIDS)
            self.assertNotIn("target", r)
        with self.assertRaises(ValueError):
            validate(rows[:-1])

    def test_grouped_controls(self):
        rows = design(PIDS)
        by, cases = defaultdict(list), defaultdict(list)
        for r in rows:
            if r["phase"] == "down":
                by[r["pair"]].append(r)
            cases[r["chain"]].append(r)
        self.assertEqual(len(by), 64)
        for g in by.values():
            self.assertEqual(len({(r["prefix"], r["n"], r["seed"]) for r in g}), 1)
            self.assertEqual({r["text"] for r in g}, set(SIT))
            suffixes = [tuple((t["seed"], t["text"], t["n"]) for t in cases[r["chain"]][1:]) for r in g]
            self.assertEqual(len(set(suffixes)), 1)
        for clip in cases.values():
            self.assertEqual([r["turn"] for r in clip], list(range(1, len(clip)+1)))

    def test_two_lengths(self):
        a = [r for r in design(PIDS) if r["phase"] == "single"]
        self.assertEqual(set(Counter((r["prefix"], r["seed"], r["text"]) for r in a).values()), {2})
        self.assertEqual(len({r["action"] for r in a}), 22)

    def test_traffic(self):
        a = traffic(PIDS)
        self.assertEqual(len({r["text"] for r in a}), 80)
        self.assertEqual(Counter(r["num_frames"] for r in a), {90:40, 180:40})
        self.assertEqual(set(Counter(r["prefix"] for r in a).values()), {5})

    def test_detect_duplicates(self):
        a = design(PIDS)
        a[1] = deepcopy(a[0])
        with self.assertRaises(ValueError):
            validate(a)


class TransferTest(unittest.TestCase):
    def test_complete(self):
        y = np.r_[np.full(18, .92), np.linspace(.92, .16, 32), np.full(41, .16)]
        a = descent(y, y[1:] > .68, y[1:] < .31, True)
        self.assertTrue(a["transition"])
        self.assertFalse(descent(y, y[1:] > .68, y[1:] < .31, False)["transition"])

    def test_cut(self):
        y = np.r_[np.full(45, .92), np.full(46, .16)]
        a = descent(y, y[1:] > .68, y[1:] < .31, True)
        self.assertTrue(a["seat_end"])
        self.assertFalse(a["transition"])
        self.assertFalse(descent(y*0+.16, y[1:] < 0, y[1:] > 0, True)["transition"])

    def test_no_invented_stand(self):
        a = dict(transition=True)
        self.assertFalse(pose_target("rise", "up", a, False, True))
        self.assertFalse(pose_target("sit", "down", a, False, True))
        self.assertTrue(pose_target("rise", "up", a, True, True))

    def test_only_during(self):
        s = dict(during=False, other_side=False, raw=True, seam=True)
        self.assertFalse(pose_target("nod", "multi", s, True, True))
        self.assertFalse(pose_target("nod", "multi", {**s, "during":True}, True, False))
        self.assertTrue(pose_target("nod", "multi", {**s, "during":True}, True, True))
        self.assertFalse(pose_target("point_r", "multi",
                                    {**s, "during":True, "other_side":True}, True, True))
        self.assertIsNone(pose_target(next(iter(OOD)), "single", {}, True, True))

    def test_incomplete_pose(self):
        valid = np.ones(90, bool)
        other = np.zeros(90, bool)
        self.assertTrue(held(valid, other))
        other[:5] = True
        self.assertFalse(held(valid, other))
        valid[-4:] = False
        self.assertFalse(stable(valid))

    def test_cumulative_yaw(self):
        def orient(x):
            q = np.eye(3)[None, None].repeat(len(x), axis=0).repeat(22, axis=1)
            q[:, 0] = yaw_matrix(np.radians(np.array(x)))
            return q
        self.assertAlmostEqual(chain_turn([orient([170., -170.])]), 20.)
        self.assertAlmostEqual(chain_turn([orient([0., 49.]), orient([90., 98.])]), 98.)

    def test_thresholds(self):
        v = np.zeros((90, 4))
        v[0, 1] = -.051
        v[:, 2] = -.05
        s = summary(v, v[0])
        self.assertEqual(s["hands5"], 1)
        self.assertEqual(s["hands_late"], 0)
        self.assertTrue(s["hands_past"])
        self.assertFalse(s["feet5"])
        a = dict(shoulder=dict(release=1000., peak=1001., join=0.), turns=False, seam=True)
        r = risk(a, s)
        self.assertTrue(r["hands"] and r["shoulder_any"])
        self.assertFalse(r["onset"] or r["turn"])
        a["shoulder"].update(peak=1000., join=1010.)
        self.assertTrue(risk(a, s)["shoulder_any"])


class MechanismTest(unittest.TestCase):
    def test_frozen_parser(self):
        j = np.zeros((20, 22, 3))
        j[:, 0, 1] = .92
        kinds = [parse(text, j).kind for text in SIT]
        self.assertEqual(kinds, [CHANGE, EXPRESS, CHANGE, EXPRESS])
        self.assertTrue(all(parse(t, j).text == t for t in SIT))

    def test_no_seated_release_from_standing(self):
        args = (torch.tensor([20, 20]), torch.tensor([CHANGE, CHANGE]),
                torch.eye(3)[[1, 2]], torch.ones(2, 200, 5, dtype=torch.bool))
        rel = keep_history(*args)[-1]
        self.assertFalse(rel[0].any())
        self.assertTrue(rel[1, 20:].all())

    def test_symmetric_treatment(self):
        self.assertEqual([treatment(i) for i in range(4)], [EXPRESS, CHANGE, CHANGE, EXPRESS])
        row = dict(index=0, original=CHANGE, forced=EXPRESS, state=1, unchanged_text=True,
                   stand=True, b18=True, floor_release=False, floor_quiet=False,
                   floor_express=False, heading=False)
        check_trace(row, 0, CHANGE)
        with self.assertRaises(ValueError):
            check_trace({**row, "unchanged_text":False}, 0, CHANGE)
        with self.assertRaises(ValueError):
            check_trace({**row, "floor_release":True}, 0, CHANGE)


class EvidenceTest(unittest.TestCase):
    @staticmethod
    def row(phase, **kw):
        return dict(dict(chain="C01", phase=phase, task=True, structure=True, safe=True,
                         prefix="S01", n=90, form=1, study_task=True), **kw)

    def test_unknown_action_not_credited(self):
        from round12.ledger import join
        a = join([self.row("down"), self.row("seated", task=None), self.row("up")], 0.)
        self.assertTrue(a["structure"] and a["technical"])
        for k in ("task","clean","baseline"):
            self.assertIsNone(a[k])

    def test_segment_and_chain_have_distinct_turn_origins(self):
        from round12.ledger import join
        rows = [self.row(s) for s in ("down","seated","up")]
        self.assertTrue(join(rows, 90.)["clean"])
        b = join(rows, 91.)
        self.assertTrue(b["task"])
        self.assertFalse(b["clean"] or b["technical"] or b["safe"])

    def test_keep_prior_failure_in_denominator(self):
        from round12.ledger import join
        rows = [self.row("down", structure=False, task=False), self.row("seated"), self.row("up")]
        b = join(rows, 0.)
        self.assertEqual(b["first"], "down")
        self.assertFalse(b["structure"] or b["task"] or b["clean"])
        with self.assertRaises(ValueError):
            join(rows[:2], 0.)

    def test_motion_contact_reported_independently(self):
        from round12.ledger import join
        b = join([self.row("multi", safe=False), self.row("multi"), self.row("multi")], 0.)
        self.assertTrue(b["task"] and b["structure"])
        self.assertFalse(b["clean"] or b["technical"])

    def test_cluster_delta(self):
        from round12.ledger import compare
        a = {f"{p}_{k}":(p,p=="S01") for p in ("S01","S02") for k in range(3)}
        b = {k:(p,False) for k,(p,_) in a.items()}
        r = compare(a,b)
        self.assertEqual(r["interval"],[0.,100.])
        self.assertEqual([r[k] for k in ("clusters","n","gain","loss","points")],[2,6,3,0,50.])
        self.assertEqual(r,compare(a,b))
        b["S01_1"]=("S02",False)
        with self.assertRaises(ValueError):
            compare(a,b)
        del b["S01_0"]
        with self.assertRaises(ValueError):
            compare(a,b)

    def test_exclude_unscored(self):
        from round12.ledger import rate, quant
        self.assertEqual(rate([{"x":v} for v in (True, None, False)],"x"),[1,2])
        self.assertEqual(rate([{"x":None}],"x"),[0,0])
        self.assertEqual(quant([]), [])
        with self.assertRaises(ValueError):
            quant([1., np.nan])

    def test_detect_inherited_and_persistent_depth(self):
        y = np.zeros((90,4))
        y[0,1] = -.052
        y[6:9,2]=-.051
        s = summary(y, np.array([0.,-.06,.03,0.]))
        self.assertEqual([s[k] for k in ("hands5","feet5","hands_late","feet_late")],[1,3,0,3])
        self.assertTrue(s["hands_past"])
        self.assertFalse(s["feet_past"])


if __name__ == "__main__":
    unittest.main()
