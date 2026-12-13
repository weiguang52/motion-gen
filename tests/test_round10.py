"""CPU-only checks for Round 10 observation, training, inference and independent diagnostics."""
import unittest

import numpy as np
import torch

from round1.codec import rot6d_to_matrix
from round7.natural import NaturalFlow
from round10.audit import paired
from round10.axes import basis
from round10.bank import reflect
from round10.bouts import spans
from round10.context import ContextField, Intervals
from round10.field import WindowField, ObservedDraw, COUNTS
from round10.metrics import point, wave
from round10.selection import preference
from round10.train import masked_mse
from round10.windows import window


class SourceTest(unittest.TestCase):
    def test_missing_axis(self):
        with self.assertRaises((RuntimeError, ValueError, AssertionError)):
            basis(np.zeros(3), np.zeros(3), np.array([1., 0., 0.]))

    def test_anatomical_axes(self):
        for sign in (1., -1.):
            ray = np.array([sign, 0., 0.])
            a = basis(np.array([0., sign, 0.]), np.zeros(3), ray)
            b = basis(np.array([0., 0., 1.]), np.zeros(3), ray)
            q = a @ b.T
            self.assertAlmostEqual(np.linalg.det(q), 1.)
            np.testing.assert_array_equal(q @ ray, ray)
            np.testing.assert_array_equal(q[:, 2], [0., sign, 0.])

    def test_reflection_is_a_rotation(self):
        r = np.random.default_rng(185)
        m = np.zeros(10)
        m[[1, 4, 6, 8]] = 1
        x = r.normal(size=(35, 60))*m.repeat(6)
        y, side = reflect(x, m)
        self.assertEqual(list(np.flatnonzero(side)), [2, 5, 7, 9])
        self.assertFalse(y[:, ~side.astype(bool).repeat(6)].any())
        a = rot6d_to_matrix(x.reshape(35, 10, 6)[:, 8])
        b = rot6d_to_matrix(y.reshape(35, 10, 6)[:, 9])
        flip = np.diag([-1., 1., 1.])
        np.testing.assert_allclose(b, flip @ a @ flip, atol=1.e-6)
        np.testing.assert_array_equal(reflect(y, side)[0], x)

    def test_window_coverage(self):
        for n in (56, 90, 220):
            for core in ((0, 40), (15, n-1), (4, 37)):
                for length in (75, 90, 150, 180):
                    for u in (0., .37, .99999):
                        start, size = window(n, core, length, u)
                        self.assertTrue(0 <= start < start+size <= n)
                        a, b = core
                        self.assertEqual(min(b, start+size)-max(a, start), min(b-a, size))
                        self.assertEqual(size, min(n, length))

    def test_invalid_budget(self):
        for args in [(40, (17, 41), 75, .3), (40, (9, 10), 181, .4), (40, (0, 20), 90, 1.)]:
            with self.assertRaises((RuntimeError, ValueError, AssertionError)):
                window(*args)

    def test_balanced(self):
        rows = []
        for k in COUNTS:
            for i in range(16):
                g = k.split("_")[0]+"-"+str(i)
                rows.append(dict(key=k, actor=g, group=g, frames=139, core=[5, 110]))
        def sample():
            return ObservedDraw(rows, 8, list(range(len(rows))))
        first, second = sample(), sample()
        for _ in range(16):
            a, b = first.select(), second.select()
            self.assertEqual(a, b)
            self.assertEqual(len(a), sum(COUNTS.values()))
            self.assertEqual(len({rows[j]["group"] for j, _, _ in a}), len(a))
        for j, offset, n in Intervals(first).select():
            self.assertTrue(5 <= offset < offset+n <= 110)


class VelocityTest(unittest.TestCase):
    def test_only_observed_velocity(self):
        v = torch.tensor([[[2., 200.]], [[-2., -99.]]], requires_grad=True)
        active = torch.tensor([[[True, False]], [[True, False]]])
        out = masked_mse(v, torch.ones_like(v), torch.zeros_like(v), active)
        self.assertEqual(out.item(), 5.)
        out.backward()
        self.assertTrue(torch.equal(v.grad, torch.tensor([[[1., 0.]], [[-3., 0.]]])))

    def setUp(self):
        torch.manual_seed(34)
        self.base = NaturalFlow(2).eval()
        self.model = WindowField(self.base, 32)
        self.flow = ContextField(self.model)
        self.args = [torch.randn(2, 180, 60), torch.tensor([0., .9375]), torch.randn(2, 128),
                     torch.ones(2, 10), torch.arange(180)[None] < torch.tensor([75, 180])[:, None]]

    def test_closed_matches_r8(self):
        self.assertTrue(torch.equal(self.base(*self.args), self.flow(*self.args)))
        self.assertTrue(all(not p.requires_grad for p in self.model.parameters()))

    def test_endpoint_mask_and_time(self):
        with torch.no_grad():
            self.flow.net[-1].bias.fill_(.035)
            self.model.out[-1].bias.fill_(.01)
        self.args[3][:, [2, 5, 7, 9]] = 0
        delta = self.flow(*self.args)-self.base(*self.args)
        self.assertTrue(delta.isfinite().all())
        self.assertFalse(delta[0, 75:].any())
        self.assertFalse(delta.reshape(2, 180, 10, 6)[:, :, [0, 2, 3, 5, 7, 9]].any())
        self.assertGreater(float(delta.abs().max()), .001)

    def test_no_padding_leak(self):
        with torch.no_grad():
            self.flow.net[-1].weight.normal_(std=.01)
            self.model.out[-1].weight.normal_(std=.01)
        before = self.flow(*self.args)[0, :75].detach()
        self.args[0][0, 75:] += 10.
        after = self.flow(*self.args)[0, :75].detach()
        self.assertTrue(torch.equal(before, after))

    def test_linear_graph_capture(self):
        from torch.fx.experimental.proxy_tensor import make_fx
        with torch.no_grad():
            self.flow.net[-1].weight.normal_(std=.01)
            graph = make_fx(self.flow)(*self.args)
            self.args[1] = torch.tensor([.125, .5])
            self.assertTrue(torch.allclose(graph(*self.args), self.flow(*self.args), atol=1.e-6))


class DiagnosticsTest(unittest.TestCase):
    def test_wave_vs_pump(self):
        x = np.linspace(0., np.pi*8, 121)
        w = np.stack([.2*np.sin(x), .17+.02*np.cos(x), .1+0*x], axis=1)
        v = np.stack([.14+.02*np.cos(x), .2+.15*np.sin(x), .1+0*x], axis=1)
        self.assertTrue(wave(w, w)["full"])
        self.assertFalse(wave(v, v)["full"])
        self.assertTrue(list(spans(w, w, False)))
        self.assertFalse(list(spans(v, v, False)))

    def test_return_to_idle_is_not_another_reach(self):
        x = np.r_[np.linspace(.1, .5, 14), np.full(76, .5), np.linspace(.5, .1, 12)]
        arm = np.stack([x, x*0, x*0], axis=1)
        self.assertTrue(point(arm)["single"])
        self.assertFalse(point(arm)["repeated"])
        arm[45:59, 0] -= .2
        self.assertTrue(point(arm)["repeated"])
        self.assertFalse(point(arm)["single"])

    def test_repeated_lift_and_missing_arm(self):
        arm = np.zeros((90, 3))
        self.assertFalse(point(arm)["single"])
        arm[:, 0] = .48
        arm[30:40, 1] -= .18
        self.assertTrue(point(arm)["repeated"])

    def test_resampling_unit(self):
        a = {i: dict(task="point_l", prefix=str(i), length=90, seed=i, group=i//4,
                     single=False) for i in range(8)}
        b = {k: dict(v, single=k < 4) for k, v in a.items()}
        m = paired(a, b, "group", "single", "point")
        self.assertEqual((m["clusters"], m["gains"], m["losses"]), (2, 4, 0))
        self.assertEqual(m["delta_pp"], 50.)

    def test_preference_prioritizes_preservation(self):
        a = dict(seams=528, shake=44, nod=42, repeat=45, passed=490, short=29, point_l=44, point_r=43)
        m = dict(study=a, display=dict(salute=44), contact=dict(clap=dict(any_hit=0)))
        d = {str(seed): dict(aggregate=dict(wave=dict(full=41, quick=0, width_cm=37.),
                  point=dict(repeated=10, single=30))) for seed in (20261213, 20261214)}
        first = preference(m, d)
        a["shake"] = 8
        self.assertGreater(first["priority"], preference(m, d)["priority"])


class DirectionAudit(unittest.TestCase):
    def test_onset_links_include_three_digit_ids(self):
        from round10.probe_report import review_links
        ids=("91_proof","95_arc","99_proof","103_arc","104_arc")
        actions=("point_r","wave_r","point_l","wave_l","wave_l")
        html,guide=review_links([dict(key=k,actions=[a],frames=110,group=k.split("_")[1])
                                 for k,a in zip(ids,actions,strict=True)])
        self.assertEqual(guide,"95、91")
        self.assertIn('Round10_Review.html#103_arc',html)
        self.assertNotIn("104_arc",html)
        self.assertEqual(html.count("href="),4)

    def test_terminal_observation_keeps_raw_inputs(self):
        from round10.probe import describe
        x=torch.tensor([1.,0.,0.,1.,0.,0.]).repeat(2,90,2)
        x[0,9:,6:]=torch.tensor([0.,-1.,1.,0.,0.,0.])
        old=x.clone()
        turn,rest=describe(x)
        torch.testing.assert_close(x,old,rtol=0,atol=0)
        self.assertEqual((turn["joint"],turn["frame"],turn["peak"]),(17,9,2700.))
        self.assertEqual((turn["min_pair"],rest["peak"]),(1.,0.))

    def test_shoulder_step_is_in_future_coordinates(self):
        from round10.onset import peak, markers
        q=np.broadcast_to(np.eye(3),(90,22,3,3)).copy()
        j=np.zeros((90,22,3))
        q[9:,17]=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        j[9:,21,0]=.2
        v=peak(q,j)
        self.assertEqual((v["joint"],v["frame"],v["wrist_cm"]),(17,9,20.))
        self.assertAlmostEqual(v["peak"],2700.)
        self.assertTrue(v["high"])
        self.assertFalse(peak(q[9:],j[9:])["high"])
        self.assertEqual(markers({"tag":"primary"},{}),[])
        with self.assertRaises(ValueError):
            peak(q[:1],j[:1])

    def test_hand_duration_breakdown(self):
        from round10.tables import by_side
        rows = [dict(task=act+"_"+side, length=n, full=n == 180,
                     repeated=side == "r" and n == 180, half=36 if i == 3 else 12,
                     lateral=.75) for act in ("wave","point")
                for side in ("l","r") for n in (90,180) for i in range(32)]
        waves = by_side(rows,"wave")
        points = by_side(rows,"point")
        self.assertEqual(waves["额外 · 3 秒左手完整横摆 / 32"],0)
        self.assertEqual(waves["额外 · 6 秒左手完整横摆 / 32"],32)
        self.assertEqual(waves["额外 · 3 秒右手单程超过 35 帧 / 32"],1)
        self.assertEqual(points["额外 · 6 秒右手重复风险 / 32"],32)
        self.assertEqual(points["额外 · 6 秒左手重复风险 / 32"],0)
        with self.assertRaises((RuntimeError,ValueError,AssertionError)):
            by_side(rows[:-1],"point")

    def test_height_needs_to_overlap_the_reach(self):
        from round10.direction import angle_evidence
        x = np.zeros((90,3))
        x[10:35,0] = .46
        x[50:70,1] = .28
        self.assertEqual(angle_evidence(x)["reason"],"timing")
        x[16:25,1] = .17
        self.assertEqual(angle_evidence(x)["reason"],"hit")
        x[16:25,1] = .15
        self.assertEqual(angle_evidence(x)["reason"],"timing")
        x[50:70,1] = 0.
        self.assertEqual(angle_evidence(x)["reason"],"height")

    def test_fixed_pose_is_not_a_reach(self):
        from round10.direction import angle_evidence
        x = np.tile([.43,.23,0.], (40,1))
        self.assertEqual(angle_evidence(x)["reason"],"motion")


class TerminalGeometry(unittest.TestCase):
    """Two simple, symmetric arm chains. No external mesh or GPU required."""

    @staticmethod
    def setup_pose():
        from round6.plane import expmap
        from round10.clearance import Correction
        op = Correction.__new__(Correction)
        torch.nn.Module.__init__(op)
        op.sign = torch.tensor([[1.], [-1.]])
        op.rig = torch.zeros(22, 3)
        op.rig[13:15, 0] = torch.tensor([.023, -.023])
        op.rig[16:18] = op.rig[13:15]
        op.rig[18:20] = op.rig[16:18] + torch.tensor([0., 0., .27])
        op.rig[20:22] = op.rig[18:20] + torch.tensor([0., 0., .22])
        op.upper = op.rig[18:20] - op.rig[16:18]
        op.lower = op.rig[20:22] - op.rig[18:20]
        op.cloud = torch.tensor([[0., 0.], [-.034, .034], [0., 0.]]).repeat(2, 1, 1)
        q = torch.eye(3).repeat(2, 18, 22, 1, 1)
        q[..., 20:22, :, :] = expmap(torch.tensor([[0.,0.,-1.43], [0.,0.,1.43]]))
        return op, q

    def test_same_correction_with_batch_permutation(self):
        op, q = self.setup_pose()
        gate = torch.ones(2, 18, 1, 1)
        gate[1] = 0.
        y = op.clearance(q, gate)
        torch.testing.assert_close(y, op.clearance(q.flip(0), gate.flip(0)).flip(0))
        torch.testing.assert_close(y[1], q[1], atol=1.e-6, rtol=0)
        self.assertTrue(torch.equal(y[:, :, :16], q[:, :, :16]))
        torch.testing.assert_close(torch.linalg.det(y), torch.ones_like(y[...,0,0]))

    def test_opposed_palms(self):
        op, q = self.setup_pose()
        n = torch.tensor([1.,0.,0.]).expand(2,18,1,3)
        self.assertLess(op.gap(*op.arms(q), n).max().item(), -.01)
        y = op.clearance(q, torch.ones(2,18,1,1))
        self.assertGreater(op.gap(*op.arms(y), n).min().item(), 0.)
        op.rig[[13,16,18,20],0] += .5
        torch.testing.assert_close(op.clearance(q, torch.ones(2,18,1,1)), q, atol=1.e-6, rtol=0)

    def test_display_axes_and_raw_trace(self):
        from round10.review import wrist
        x = np.zeros((60,201))
        x[:,75:135] = np.tile([1.,0.,0.,1.,0.,0.],10)
        rig = np.zeros((22,3))
        rig[20,0], rig[21,0] = .47, -.47
        a, b = [wrist(dict(native=x, rest=rig), k) for k in ("point_l","point_r")]
        self.assertEqual(a["mm"], b["mm"])
        self.assertEqual(a["mm"][0],[470,0,0])
        self.assertTrue(b["info"]["single"])

    def test_motion_view_has_no_external_data(self):
        from round10.package import inline
        import json
        example = {"prompt": "</script><script>unsafe()</script>"}
        escaped = inline(example)
        self.assertNotIn("<", escaped)
        self.assertEqual(json.loads(escaped), example)


if __name__ == "__main__":
    unittest.main()
