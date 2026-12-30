"""Offline regression tests. No check requires private motion, weights or a GPU."""
import random
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn

from round11.ballots import LEVELS, validate, unique, summarize
from round11.blind import allocate
from round11.capacity import interpolation, least_squares
from round11.challenge import TASKS, check_families
from round11.early import build
from round11.onset import metrics, stats
from round11.packing import Bias, packed, keep_positions
from round11.release import Boundary, connect, lift, rotation, log_lift

ERRORS = (ValueError, RuntimeError)


def turn(degrees):
    a = torch.zeros((len(degrees), 3), dtype=torch.float64)
    a[:, 1] = torch.deg2rad(torch.as_tensor(degrees, dtype=a.dtype))
    return rotation(a)[None, :, None]


class RotationTest(unittest.TestCase):
    def test_pi_and_repeated_identity(self):
        g = torch.Generator().manual_seed(23373)
        v = torch.randn((2, 12, 10, 3), generator=g, dtype=torch.float64)
        v[:, 0] = 0.
        v[:, 3] = torch.nn.functional.normalize(v[:, 3], dim=-1)*torch.pi
        m = rotation(v)
        torch.testing.assert_close(rotation(log_lift(lift(m))), m, atol=1.e-7, rtol=1.e-7)
        torch.testing.assert_close(m.det(), torch.ones_like(m[..., 0, 0]))

    def test_near_pi_is_one_lift(self):
        prior = turn([0., 0.])
        target = turn(np.linspace(170., 194., 18))
        out = connect(prior, target, False)
        step = out[:, 1:].transpose(-1, -2)@out[:, :-1]
        self.assertLess(float(log_lift(lift(step)).norm(dim=-1).max()), .36)
        self.assertTrue(torch.equal(out[:, -1], target[:, -1]))
        self.assertTrue(torch.isfinite(out).all())

    def test_rotational_equivariance(self):
        prior, x, w = turn([30., 32.]), turn(range(-50, -14, 2)), turn([80.])
        torch.testing.assert_close(connect(w@prior, w@x), w@connect(prior, x))

    def test_moving_target_retains_last_frame(self):
        x = turn(range(18))
        out = connect(turn([-3., 0.]), x)
        torch.testing.assert_close(out[:, -1], x[:, -1])
        other = connect(turn([-3., 0.]), x, False)
        self.assertGreater(float((out-other).abs().max()), .01)
        torch.testing.assert_close(connect(turn([0., 0.]), turn([0.]*18)), turn([0.]*18))


class Stub:
    part = torch.arange(201)
    head = SimpleNamespace(plane=SimpleNamespace(rest=torch.zeros(22, 3)))

    def conditions(self, clean, *args):
        ref = clean[:, -1:]
        blend = torch.ones(3, 340, 201)
        express = torch.tensor([[1], [0], [0]], dtype=torch.bool)
        standing = torch.tensor([0, 1, 0], dtype=torch.bool)
        return (ref, blend, None, None, express, None, None, None, None, standing, None, None), ()

    def velocity(self, raw, x, t, aux, *etc):
        return aux[1]

    def terminal(self, x, v, aux, *etc):
        return v


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.motion = torch.zeros(3, 20, 201)
        self.motion[..., 3:135] = torch.tensor([1., 0., 0., 1., 0., 0.]).repeat(22)

    def test_masks_and_off_route(self):
        ad = Boundary(Stub())
        aux, _ = ad.conditions(self.motion, None, None, None)
        self.assertTrue(torch.equal(aux[0], self.motion[:, -1:]))
        self.assertTrue((aux[1][2] == 1.).all())
        for j in range(22):
            keep = j not in (13, 14, 16, 17, 18, 19, 20, 21)
            self.assertTrue((aux[1][:2, :, 3+6*j:9+6*j] == float(keep)).all())

    def test_transition_and_tail_unchanged(self):
        ad = build(Stub(), "b18")
        aux, _ = ad.conditions(self.motion, None, None, None)
        x = self.motion[:, :1].repeat(1, 340, 1)
        x[..., 99:105] = turn([125.])[0, 0, 0, :, :2].flatten().float()
        v = torch.zeros_like(x)
        result = ad.terminal(x, v, aux, torch.zeros(201), torch.ones(201), torch.ones(201, dtype=torch.bool))
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.equal(result[2], v[2]))
        self.assertTrue(torch.equal(result[:, 18:], v[:, 18:]))
        self.assertTrue(torch.equal(result[:, :, :75], v[:, :, :75]))
        self.assertGreater(float(result[0, 0, 99:105].abs().max()), 1.)

    def test_no_euclidean_pull_at_last_step(self):
        for label in ("b12", "a08", "a16", "v18"):
            ad = build(Stub(), label)
            aux, _ = ad.conditions(self.motion, None, None, None)
            vel = ad.velocity(None, None, torch.full((3,), .9375), aux, None, None, None, None)
            self.assertEqual(float(vel[0, 0, 99]), 0.)
            self.assertEqual(float(vel[2, 0, 99]), 1.)
        with self.assertRaises(ERRORS):
            build(Stub(), "unknown")


class AuditTest(unittest.TestCase):
    def test_interior_missed_by_seam(self):
        q = np.tile(np.eye(3), (42, 22, 1, 1))
        j = np.zeros((42, 22, 3))
        q[11:, 17] = turn([50.]).numpy()[0, 0, 0]
        j[11:, 21, 1] = .21
        r = metrics(q, j)
        self.assertEqual((r["joint"], r["frame"], r["join"]), (17, 9, 0.))
        self.assertAlmostEqual(r["at_peak_cm"], 21.)
        self.assertEqual(stats([r])["onset_events"], 1)
        self.assertEqual(stats([r])["later_events"], 0)

    def test_delayed_spike_still_detected(self):
        q = np.tile(np.eye(3), (45, 22, 1, 1))
        q[30:, 16] = turn([65.]).numpy()[0, 0, 0]
        j = np.zeros((45, 22, 3))
        r = stats([metrics(q, j)])
        self.assertEqual((r["release_events"], r["later_events"]), (0, 1))
        j[1, 3] = np.nan
        with self.assertRaises(ERRORS):
            metrics(q, j)

    def test_capacity_upper_bounds(self):
        x = np.arange(76.)[:, None]
        e = np.tile(3.+1.1*x, (1, 6))
        linear = interpolation(76)
        self.assertEqual(linear.shape, (76, 26))
        self.assertLess(least_squares(linear, linear)[0], 1.e-12)
        self.assertLess(least_squares(e, np.tile(x, (1, 6)))[1], 1.e-12)
        self.assertGreater(least_squares((-1.)**x, x)[0], 20.)

    def test_exclusion_and_balance(self):
        check_families(["a person looks around"])
        with self.assertRaises(ERRORS):
            check_families(["a person plays a piano"])
        inputs = [dict(case_id=f"{k}{i}", action=k) for k, *_ in TASKS for i in range(8)]
        a = allocate(inputs, random.Random(934))
        self.assertEqual(len(a), 2*len(inputs))
        self.assertEqual(sum(r["right"] for r in a.values()), len(inputs))
        self.assertNotEqual(a, allocate(inputs, random.Random(555)))


class PackedTest(unittest.TestCase):
    def test_fixed_text_offset(self):
        for start in (False, True):
            q = torch.arange(520)
            x = keep_positions(q, start)
            j = 200+int(start)
            self.assertTrue(torch.equal(x[:j], q[:j]))
            self.assertTrue(torch.equal(x[j:], q[360+int(start):]))
        with self.assertRaises(ERRORS):
            keep_positions(torch.arange(127), True)

    def test_motion_mask_and_padding(self):
        x = torch.ones(2, 360, 3)
        def model(x, x_mask_temporal):
            self.assertEqual(x.shape[1], 200)
            self.assertEqual(x_mask_temporal.shape[1], 200)
            return x
        out = packed(model)(x=x, x_mask_temporal=torch.arange(360)[None] < 140)
        self.assertTrue(torch.equal(out[:, :200], x[:, :200]))
        self.assertFalse(out[:, 200:].any())

    def test_full_and_compact_bias(self):
        bias = Bias(SimpleNamespace(projection=nn.Identity(), offset=torch.randn(2, 360, 4)))
        x = torch.randn(2, 360, 4)
        self.assertTrue(torch.equal(bias(x)[:, :200], bias(x[:, :200])))


class BallotTest(unittest.TestCase):
    def setUp(self):
        self.rows = {"001": {"A_meaning": 0, "A_natural": 2, "B_meaning": 3, "B_natural": 1,
                             "preference": 0, "note": "visible only"},
                     "002": {"A_meaning": 2, "A_natural": 3, "B_meaning": 1, "B_natural": 0,
                             "preference": 3}}
        self.src = dict(version=1, code="batch", answers=self.rows, **LEVELS)
        self.key = {"001": {"right": True}, "002": {"right": False}}

    def test_sealed_flip_and_unknown(self):
        values = validate(self.src, "batch", self.key)
        self.assertNotIn("note", values["001"])
        tally = summarize(values, self.key)
        self.assertEqual(tally["preference"]["r8"], 1)
        self.assertEqual(tally["preference"]["neither"], 1)
        self.assertEqual(tally["counts"]["r11"]["meaning"], [0,0,1,1])
        self.assertEqual(tally["counts"]["r8"]["natural"], [1,0,1,0])

    def test_progress_only(self):
        del self.rows["001"]["B_natural"]
        progress = validate(self.src, "batch", self.key)
        self.assertEqual(list(progress), ["002"])
        with self.assertRaises(ERRORS):
            summarize(progress, self.key)

    def test_foreign_and_ambiguous_results_rejected(self):
        with self.assertRaises(ERRORS):
            unique([("001", 1), ("001", 1)])
        with self.assertRaises(ERRORS):
            validate(self.src, "foreign", self.key)
        with self.assertRaises(ERRORS):
            validate(dict(self.src, concepts=["ok"]), "batch", self.key)
        for v in (False, 4, 2., None, -1):
            self.rows["001"]["A_meaning"] = v
            with self.assertRaises(ERRORS):
                validate(self.src, "batch", self.key)

    def test_same_side_preference(self):
        self.rows["001"]["preference"] = 1
        self.rows["002"]["preference"] = 0
        self.assertEqual(summarize(self.rows, self.key)["preference"]["r11"], 2)


class EvidenceTest(unittest.TestCase):
    def test_rotation_half_turn_is_continuous(self):
        # Independent shortest-path interpolation would choose incompatible signs.
        prior = turn([0.,0.]).reshape(1,2,1,3,3)
        target = turn(np.linspace(163.,197.,18)).reshape(1,18,1,3,3)
        q = connect(prior,target,False)
        product = q[:,1:].transpose(-1,-2) @ q[:,:-1]
        angles = torch.acos(((product.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2).clamp(-1.,1.))
        self.assertLess(float(angles.max()), .4)
        self.assertTrue(torch.equal(q[:,-1],target[:,-1]))

    def test_first_24_window_inclusive(self):
        q = np.tile(np.eye(3), (42,22,1,1))
        j = np.zeros((len(q),22,3))
        for at in (1,2,3,16,17,25,26,41):
            v = q.copy()
            v[at:,16] = np.diag([1.,-1.,-1.])
            scores = stats([metrics(v,j)])
            self.assertEqual(scores["join_events"], int(at == 2))
            self.assertEqual(scores["onset_events"], int(3 <= at <= 16))
            self.assertEqual(scores["release_events"], int(3 <= at <= 25))
            self.assertEqual(scores["later_events"], int(at > 25))
            self.assertEqual(scores["peak_events"], int(at >= 3))


class DiagnosticTest(unittest.TestCase):
    def test_turn_reversal_changes_the_increment(self):
        from round11.dynamics import increments
        basis = np.tile(np.eye(3), (39,22,1,1))
        basis[:,16] = turn(np.tile([0.,10.],20)[:39])[0,:,0].numpy()
        result = increments(basis)
        self.assertAlmostEqual(result["shoulder"],300.,places=5)
        self.assertAlmostEqual(result["shift"],600.,places=5)
        self.assertEqual(result["hand"],0.)

    def test_same_action_condition_definition(self):
        from round11.evidence import wave_checks
        x = dict(full=True, turns=1, width=.2, sweep=.15, half=12, lateral=.6, raised=35)
        y = dict(x,full=False,half=37)
        self.assertEqual(wave_checks([x,y])[:6],[1,0,0,0,1,0])
        with self.assertRaises(ERRORS):
            wave_checks([dict(y,full=True)])

    def test_distinct_blind_families_and_lengths(self):
        from round11.package import shortlist
        slots = [dict(title=title,frames=n,id=j) for _,title,*_rest in TASKS
                 for n in (110,200) for j in range(8)]
        random.Random(51).shuffle(slots)
        chosen = shortlist(slots)
        self.assertEqual(len({(a["title"],a["frames"]) for a in chosen}),24)
        self.assertEqual(chosen[0],slots[0])
        with self.assertRaises(ERRORS):
            shortlist([s for s in slots if s["frames"]==110])

    def test_no_inline_script_injection(self):
        import json
        from round11.package import safe
        text = 'A character says "</script><script>x</script>"'
        payload = safe({"hint": text})
        self.assertNotIn("<",payload)
        self.assertEqual(json.loads(payload)["hint"],text)
        with self.assertRaises(ValueError):
            safe(float("nan"))

    def test_report_schema_and_escaping(self):
        from round11.report import SECTIONS, register, grid
        channels = [k for section in SECTIONS for k in section[3]]
        self.assertEqual(sorted(channels),sorted(register()))
        self.assertIn("&lt;", grid("core",[["R11 A", "<"]+[0]*7]))
        with self.assertRaises(ERRORS):
            grid("core",[["R11 A"]])

    def test_cut_and_direction_preserve_filter_boundary(self):
        from round11.onset import metrics
        q=np.tile(np.eye(3),(44,22,1,1))
        q[3:,13]=np.diag([1.,-1.,-1.])
        result=metrics(q,np.zeros((44,22,3)))
        self.assertEqual(result["release"],0.)
        self.assertAlmostEqual(result["global_onset"],5400.)


if __name__ == "__main__":
    unittest.main()
