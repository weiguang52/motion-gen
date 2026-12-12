"""CPU invariants for the Lite recipe. No model weights or private motion are needed."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation

from round1.codec import body, decode201, encode201
from round3.intent import CHANGE, EXPRESS, QUIET
from round4.contact import describe
from round4.control import Lite, isolated, velocity_target
from round4.hands import classify
from round4.geometry import feet, relative
from round4.objective import anchoring, penalties
from round4.rules import gate, paired
from round4.tails import extract
from round4.windows import durations, gestures, resample, rise


def motion():
    rng = np.random.default_rng(7)
    rest = rng.normal(size=(22, 3))*.13
    rot = Rotation.random(22*85, random_state=rng).as_matrix().reshape(85, 22, 3, 3)
    return encode201(body(rot, rng.normal(size=(85, 3))*.1, rest)), rest


def toy():
    d = [SimpleNamespace(motion_qkv=nn.Linear(8, 24), motion_out_proj=nn.Linear(8, 8))
         for _ in range(6)]
    return SimpleNamespace(input_encoder=nn.Linear(201, 8), double_blocks=d, single_blocks=[None]*12)


class TestFlow(unittest.TestCase):
    def test_authoritative_fk_columns(self):
        x, rest = motion()
        rig = torch.tensor(rest).float()
        u = torch.tensor(x, requires_grad=True)
        f = feet(u, rig)
        rel = relative(u, rig)
        np.testing.assert_allclose(rel.detach().numpy(), x[:, 135:], atol=1.e-6)
        np.testing.assert_allclose(f.detach().numpy(),
                                   decode201(x, rest)["joints"][:, [7, 8, 10, 11], 1], atol=1.e-6)
        f.sum().backward()
        self.assertTrue(torch.isfinite(u.grad).all())
        self.assertTrue((u.grad[:, 1] == 4).all())
        self.assertEqual(float(u.grad[:, 135:].abs().max()), 0.)

    def test_hinge_and_clearance(self):
        y = torch.tensor([[[-.02, .03, .04, .17], [.3]*4, [-1.]*4]], requires_grad=True)
        ref = torch.zeros_like(y)
        valid = torch.tensor([[True, True, False]])
        below, above = penalties(y, ref, valid)
        self.assertAlmostEqual(float(below), .05, places=5)
        self.assertGreater(float(above), 0.)
        (below+above).backward()
        self.assertLess(y.grad[0, 0, 0].item(), 0.)
        self.assertGreater(y.grad[0, 1].sum().item(), 0.)
        self.assertEqual(y.grad[0, 2].abs().max().item(), 0.)

    def test_gate_and_gradient_are_independent(self):
        x = torch.ones(3, 2, 5, requires_grad=True)
        teacher = torch.zeros_like(x, requires_grad=True)
        replay = torch.tensor([True, False, False])
        valid = torch.ones_like(x, dtype=torch.bool)
        valid[:, -1] = False
        out = isolated(x, teacher, replay)
        self.assertTrue(torch.equal(out[0], teacher[0]))
        self.assertTrue(torch.equal(out[1:], x[1:]))
        loss = anchoring(x, teacher, valid, replay)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 1.)
        self.assertIsNone(teacher.grad)
        self.assertGreater(x.grad[0, 0].sum().item(), 0.)
        self.assertFalse(x.grad[:, 1].any() or x.grad[1:].any())
        self.assertEqual(anchoring(x, teacher, valid, ~valid[:, 0, 0]).item(), 0.)

    def test_release_and_locality(self):
        model = Lite(toy())
        lengths = torch.tensor([20, 20, 20, 0, 20])
        kind = torch.tensor([EXPRESS, CHANGE, QUIET, EXPRESS, EXPRESS])
        body_mask = torch.ones(5, 100, 6, dtype=torch.bool)
        body_mask[-1, :, 0] = False
        states = torch.tensor([[0., 0., 1.]]).expand(5, 3)
        context = torch.randn(5, 100, 415)
        ref, blend, sem, rise, expr, quiet = model.reference(context, lengths, kind, states, body_mask)
        self.assertTrue((blend[0, 32:, 1] > .5).all())
        self.assertFalse(blend[0, 32:, 3+6*15].any())
        self.assertFalse(blend[1, 32:].any() or sem[1].any() or sem[:, :, 135:].any())
        self.assertTrue(rise[1, 20:].all() and quiet[2, 20:].all() and expr[0, 20:].all())
        self.assertFalse((sem[..., model.part < 2] != 0).any())
        self.assertFalse(blend[3:].any() or sem[3:].any() or rise[3:].any())
        self.assertTrue(torch.equal(ref[0, 0], context[0, 19, :201]))
        model.remove()

    def test_two_flow_semantics_do_not_transport_root(self):
        model = Lite(toy())
        lengths = torch.tensor([20, 20])
        kinds = torch.tensor([EXPRESS, CHANGE])
        state = torch.tensor([[0., 0., 1.]]).expand(2, -1)
        groups = torch.ones(2, 70, 6, dtype=torch.bool)
        cache = model.reference(torch.zeros(2, 70, 415), lengths, kinds, state, groups)
        x = torch.zeros(2, 70, 201)
        raw, teacher = torch.ones_like(x), torch.ones_like(x)*2.
        t = torch.full((2,), .5)
        args = (torch.zeros(201), torch.ones(201), torch.ones(201, dtype=torch.bool),
                torch.randn(22, 3))
        p, _ = model.field(raw, x, t, cache, teacher, *args, teacher_state=x+.5, height=False)
        q, _ = model.field(raw, x, t, cache, -teacher, *args, teacher_state=x+.5, height=False)
        self.assertTrue(torch.equal(p[..., model.part < 2], q[..., model.part < 2]))
        self.assertTrue(torch.equal(p[1, 32:], raw[1, 32:]))
        self.assertTrue(torch.equal(p[1], q[1]))
        self.assertAlmostEqual(p[0, 40, 3+6*15].item(), .94*3.+.06, places=5)
        self.assertTrue((p[0, 40, :3] < raw[0, 40, :3]).all())
        model.remove()

    def test_reconcile_only_changes_redundant_position(self):
        model = Lite(toy())
        x = torch.randn(2, 60, 201)
        state = torch.tensor([[0., 0., 1.]]).expand(2, -1)
        cache = model.reference(torch.zeros(2, 60, 415), torch.tensor([20, 20]),
                                torch.tensor([EXPRESS, CHANGE]), state, torch.ones(2, 60, 6, dtype=torch.bool))
        args = (x, x, torch.full((2,), .45), cache, x, torch.zeros(201), torch.ones(201),
                torch.ones(201, dtype=torch.bool), torch.randn(22, 3))
        a, _ = model.field(*args)
        b, _ = model.field(*args, reconcile=True)
        self.assertTrue(torch.equal(a[..., :135], b[..., :135]))
        self.assertTrue(torch.equal(a[1], b[1]))
        self.assertFalse(torch.equal(a[0, 20:, 135:], b[0, 20:, 135:]))
        self.assertTrue(torch.isfinite(b).all())
        model.remove()

    def test_velocity_endpoint(self):
        x = torch.randn(2, 10, 201)
        goal = torch.randn_like(x)
        t = torch.tensor([0., .9375])
        pred = velocity_target(goal, x, t)
        torch.testing.assert_close(x+(1.-t[:, None, None])*pred, goal)


class TestData(unittest.TestCase):
    def test_interpolation_rebuilds_positions_without_rewriting_history(self):
        a, rest = motion()
        x = resample(a, rest, np.linspace(20, 84, 180))
        self.assertTrue(np.array_equal(a[:20], x[:20]))
        np.testing.assert_allclose(x[-1], a[-1], atol=1.e-6)
        self.assertLess(np.max(np.abs(decode201(x, rest)["position_residual"])), 2.e-6)
        with self.assertRaises(ValueError):
            resample(a, rest, [0., 19.])

    def test_rise_is_never_cut_before_standing(self):
        rest = np.zeros((22, 3))
        rest[4:6, 1] = -.41
        rest[7:9, 1] = -.82
        rest[10:12, 1] = -.87
        rest[15, 1] = .55
        rot = np.tile(np.eye(3), (150, 22, 1, 1))
        trans = np.zeros((150, 3))
        trans[:, 1] = np.interp(np.arange(150), [19, 106], [.13, .93])
        x = encode201(body(rot, trans, rest))
        z, k = rise(x, rest, 120, 86)
        self.assertEqual(k, "native")
        self.assertTrue(np.array_equal(z, x[:140]))
        for duration in (90, 180):
            y, mode = rise(x, rest, duration, 86)
            self.assertEqual(mode, "retimed_rise")
            self.assertTrue(np.array_equal(y[:20], x[:20]))
            self.assertTrue(np.allclose(y[-15:, 1], .93))
            self.assertGreater(np.ptp(y[20:, 1]), .75)

    def test_recovery_rejects_furniture_before_read(self):
        bad = dict(kind="rise", quality={}, sample_id="test", derived=False,
                   source_provenance=dict(split="train", furniture=True, dataset="amass"))
        with self.assertRaises(ValueError):
            extract(bad, None, lambda _: self.fail("opened a furniture recording"), None)

    def test_duration_grid_and_repeated_motion(self):
        grid = durations(map(str, range(157)))
        self.assertEqual({n for ns in grid.values() for n in ns}, set(range(90, 181)))
        self.assertTrue(all(90 in ns and 180 in ns and len(set(ns)) == 4 for ns in grid.values()))
        a, rest = motion()
        for action, mode in [("wave_l", "cyclic"), ("point_r", "retimed_gesture")]:
            x, k = gestures(a, rest, 180, action)
            self.assertEqual(k, mode)
            self.assertTrue(np.array_equal(a[:20], x[:20]))
            self.assertEqual(x.shape, (200, 201))


class TestInterpretation(unittest.TestCase):
    def test_negative_case_weighting(self):
        x = describe([(np.array([-.02, -.01]), np.array([.25, .42])),
                      (np.zeros(6), np.ones(6))])
        self.assertEqual(x["cases_negative"], 1)
        self.assertEqual(x["negative_frames"], .25)
        self.assertEqual(x["negative_case_average"], .5)
        self.assertAlmostEqual(x["negative_depth_mm"], 15.)

    def test_wave_needs_both_reversal_and_width(self):
        q = np.tile(np.eye(3), (90, 22, 1, 1))
        j = np.zeros((90, 22, 3))
        self.assertEqual(classify(j, q, True)["reason"], "not_lifted")
        j[:10, 21, 1] = .2
        self.assertEqual(classify(j, q, True)["reason"], "brief")
        j[:, 21, 1] = .2
        j[:, 21, 0] = .02*np.sin(np.linspace(0, 4*np.pi, 90))
        self.assertEqual(classify(j, q, True)["reason"], "width")
        j[:, 21, 0] = np.linspace(0, .4, 90)
        self.assertEqual(classify(j, q, True)["reason"], "reversal")
        j[:, 21, 0] = .18*np.sin(np.linspace(0, 4*np.pi, 90))
        self.assertEqual(classify(j, q, True)["reason"], "hit")
        self.assertEqual(classify(j, q, False)["reason"], "not_lifted")


class TestPromotion(unittest.TestCase):
    def test_cluster_pairing(self):
        x = np.ones(200)
        group = np.repeat(np.arange(8), 25)
        d = paired(x, np.zeros_like(x), group, per_group=25)
        self.assertEqual([d[k] for k in ("lower", "upper", "delta")], [1., 1., 1.])
        with self.assertRaises(ValueError):
            paired(x, x, np.zeros(200))
        v = paired(group == 1, group == 0, group)
        self.assertLess(v["lower"], 0.)
        self.assertGreater(v["upper"], 0.)

    def test_no_rounding_or_single_metric_promotion(self):
        scores = dict(single_equal=True, single=110, side=57, hold=195, rise=96, seam=589,
                      express_warn=55, passed_rise_warn=14)
        ci = {"90": dict(lower=.001), "180": dict(lower=.002)}
        self.assertTrue(gate(scores, ci)["passed"])
        for k, v in (("passed_rise_warn", 15), ("express_warn", 56), ("rise", 95), ("seam", 588),
                     ("single_equal", False), ("side", 56), ("hold", 194), ("single", 109)):
            self.assertFalse(gate(dict(scores, **{k: v}), ci)["passed"])
        ci["180"]["lower"] = 0.
        self.assertFalse(gate(scores, ci)["passed"])


if __name__ == "__main__":
    unittest.main()
