"""Test the audit and selection only, never the production engine."""
from pathlib import Path
import hashlib
import importlib
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

from metrics import compare, loss_ids, peaks


class PhysicalTests(unittest.TestCase):
    def make(self, frame, joint, degrees):
        q = np.tile(np.eye(3), (10,22,1,1))
        c,s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
        q[frame:,joint] = [[c,-s,0],[s,c,0],[0,0,1]]
        return q

    def test_all_six_joints_have_independent_flags(self):
        for i, name in enumerate(("shoulder","shoulder","elbow","elbow","wrist","wrist")):
            v=peaks(self.make(4,i+16,35.))
            self.assertEqual((v["peak_frame"],v["peak_joint"]), (3,i+16))
            self.assertEqual(v[name+"_over"],1)
            self.assertAlmostEqual(v[name+"_peak"],1050.)
            self.assertEqual(v["over_steps"],1)

    def test_join_is_included(self):
        v=peaks(self.make(1,21,40.))
        self.assertEqual(v["peak_frame"],0)
        self.assertEqual(v["wrist_over"],1)

    def test_last_interval_counts(self):
        self.assertEqual(peaks(self.make(9,18,50.))["peak_frame"],8)
        self.assertEqual(peaks(self.make(9,18,33.3))["elbow_over"],0)

    def test_no_position_proxy(self):
        q=self.make(2,12,45.)
        self.assertEqual(peaks(q)["over_steps"],0)
        q[2,19,0,0]=np.nan
        with self.assertRaises(ValueError):
            peaks(q)
        with self.assertRaises(ValueError):
            peaks(q[:1])

    def test_swapped_pass_is_not_a_tie(self):
        self.assertEqual(loss_ids({13:1,24:0},{13:0,24:1}),[13])
        with self.assertRaises(ValueError):
            loss_ids({13:1},{24:1})
        with self.assertRaises(ValueError):
            compare("",0)
        self.assertEqual(compare("",""),0)


class Selection(unittest.TestCase):
    def test_reviewed_transport(self):
        root=Path(__file__).resolve().parents[1]/"round2/code"
        with patch.dict(os.environ,{"D":str(root)}),patch.object(sys,"path",[str(root),*sys.path]):
            a=importlib.import_module("arm6_run")
            original=(root/"transport.py").read_text()
            self.assertEqual(original.count(a.OLD),1)
            edited=original.replace(a.OLD,a.NEW)
            self.assertEqual(hashlib.sha256(edited.encode()).hexdigest(),
                "77587c022f890a3a09842f57ee8f87673dcf90be17d570a8b6842f29ebf59c42")

    def setUp(self):
        with patch.dict(os.environ,{"RUN":"/unused"}):
            self.t=importlib.import_module("timing")

    def test_balanced_launches(self):
        self.assertEqual(len(set(self.t.ORDERS)),6)
        for col in zip(*self.t.ORDERS):
            self.assertEqual([col.count(k) for k in self.t.VARIANTS],[2,2,2])

    def test_pair_then_reduce(self):
        v=np.tile([[105.,100.],[107.,101.],[110.,129.]],(6,1,1))
        report=self.t.stats(v)
        self.assertEqual(report["paired_ms"],5.)
        self.assertEqual(report["marginal_ms"],6.)

    def test_mismatched_input_is_rejected(self):
        cases=[dict(variant=k,block=b,group="focus",hot=0,frames=90,ms=100.,input_sha256=str(i))
               for k in ("RT6","C") for b in range(6) for i in range(8)]
        self.assertEqual(self.t.pairs(cases,"RT6","C","focus",0,90).shape,(6,8,2))
        cases[-1]["input_sha256"]="not paired"
        with self.assertRaises(AssertionError):
            self.t.pairs(cases,"RT6","C","focus",0,90)


if __name__ == "__main__":
    unittest.main()
