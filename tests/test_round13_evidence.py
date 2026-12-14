"""Test the reported quantities separately from the inference code."""
import json
import unittest

import numpy as np

from round13.attitude import LABELS
from round13.components import ARMS, LEVELS, summary
from round13.report import clearance, shoulder_curve, air_gaps, gap_span
from round13.stability import displacement


class Inspection(unittest.TestCase):
    def test_balance_evidence_roundtrip(self):
        row = dict(columns=LABELS, origins={}, rows={})
        self.assertEqual(json.loads(json.dumps(row, allow_nan=False)), row)
        self.assertEqual(len(set(LABELS)), 12)
        self.assertEqual(LABELS[:2], ["trunk_roll", "trunk_pitch"])

    def test_entry_and_numbering(self):
        # 20 observed frames, one 30 degree seam, a 40 degree impulse at
        # generated frame 9. A separate 90 degree head turn is irrelevant.
        q = np.broadcast_to(np.eye(3), (50,22,3,3)).copy()
        for index, joint, deg in [(20,16,30.), (28,16,70.), (34,15,90.)]:
            c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
            q[index:,joint] = [[c,-s,0.],[s,c,0.],[0.,0.,1.]]
        x = np.zeros((50,201))
        x[:,3:135] = q[...,:2].reshape(50,132)
        v = shoulder_curve(dict(past=x[:20], native=x[20:], rest=np.zeros((22,3))))
        self.assertEqual(len(v), 30)
        self.assertEqual(int(v.argmax())+1,9)
        self.assertAlmostEqual(v[8],1200.,delta=.02)
        self.assertAlmostEqual(v[0],900.,delta=.02)

    def test_foot_drift_uses_ankles_and_original_horizontal_origin(self):
        j = np.zeros((6,22,3))
        j[1:,7:9,1] = .24
        j[2,7,[0,2]] = [.03,.04]
        j[-1,8,0] = .01
        j[-1,20,2] = .99
        self.assertAlmostEqual(displacement(j+1.5),5.)

    def test_mild_threshold_and_frame_windows(self):
        phases = ("single","multi","down","seated","up")
        c = {k:np.zeros((30,4)) for k in phases}
        r = {k:dict(phase=k) for k in phases}
        c["single"][0,2] = -.01
        c["multi"][5,2] = -.015
        c["down"][6,2] = -.02
        c["seated"][23,1] = -.03
        c["up"][24,1] = -.04
        self.assertEqual(clearance(c,r)["all"][:7], [5,2,1,0,2,2,1])
        c["up"][0,1] = np.nan
        with self.assertRaises(ValueError):
            clearance(c,r)

    def test_gap_streak_and_joint_gate(self):
        curves, rows, chains = {}, {}, {}
        for i in range(256):
            k = str(i)
            n = 90 if i%2 else 180
            chains[k] = dict(clean=(i!=0) if i<128 else None)
            for j,stage in enumerate(("down","seated","up"),1):
                cid = f"{k}-{j}"
                curves[cid] = np.zeros((n,4))
                rows[cid] = dict(chain=k,n=n,phase=stage)
        curves["0-2"][:12,0]=.031
        curves["1-2"][-30:,0]=.05
        curves["2-2"][::2,0]=.1
        curves["3-2"][:,0]=.03
        curves["4-2"][-4:,3]=.035
        curves["5-1"][-4:,3]=.035
        self.assertEqual(gap_span(curves["1-2"]), (30,60))
        self.assertEqual(gap_span(curves["3-2"]), (0,0))
        report = air_gaps(curves,dict(rows=rows,chains=chains))
        self.assertEqual(report["seated"],[3,2,2,1,30])
        self.assertEqual(report["up"],[0,0,0,0,0])
        self.assertEqual(report["thresholds"][1],[3,128,127,255,125])
        self.assertEqual(report["thresholds"][2],[4,128,128,256,127])

    def test_matched_ladder(self):
        self.assertEqual(ARMS["full"],())
        for term in ("pace",*LEVELS):
            self.assertEqual(ARMS["no_"+term], (term,))
        self.assertEqual(ARMS["through_bandwidth"], LEVELS)
        for i in range(1,len(LEVELS)-1):
            self.assertEqual(ARMS["through_"+LEVELS[i-1]], LEVELS[i:])
        self.assertEqual(len(set(ARMS.values())), 17)

    def test_legacy_depth_is_paired_and_includes_first_frame(self):
        from round13.floor_mesh import compare

        def clip(hand,foot):
            return dict(hands5=hand,hands_past=hand,hands_late=False,hands_at=0,
                        hands_m=-.06 if hand else 0.,feet5=foot,feet_past=False,
                        feet_late=foot,feet_at=15,feet_m=-.07 if foot else 0.)
        clean, first, both = clip(False,False), clip(True,False), clip(True,True)
        score = compare(dict(a=first,b=both,c=clean), dict(a=clean,b=first,c=both))
        self.assertEqual(score["cleared"], ["a"])
        self.assertEqual(score["shared"], ["b"])
        self.assertEqual(score["added"], ["c"])
        self.assertEqual(score["after"]["hands"]["inherited"], 2)
        self.assertEqual(score["after"]["feet"]["late"], 1)
        with self.assertRaises(ValueError):
            compare(dict(a=first), dict(b=first))

    def test_two_contacts_count_once(self):
        x = dict(task=True,seam=True,floating=False,near=True)
        for part in ("foot","hand","body"):
            x[part], x[part+"5"], x[part+"late"] = -.06, True, True
        d = summary([x])
        self.assertEqual((d["n"],d["deep"],d["late"]),(1,1,1))
        self.assertEqual((d["foot"]["deep"],d["hand"]["deep"]),(1,1))


if __name__ == "__main__":
    unittest.main()
