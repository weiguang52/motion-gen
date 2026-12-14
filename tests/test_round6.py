"""Offline contact head tests. CPU only, no private motions or checkpoint."""
import unittest
import numpy as np
import torch

from round1.codec import PARENTS, forward_kinematics
from round3.intent import CHANGE, EXPRESS, GENERIC, QUIET
from round4.geometry import matrices
from round6.contact import ContactVelocity
from round6.objective import excess_rate, joint_hinge, objective
from round6.plane import Plane, expmap, rot


def dummy():
    rng = np.random.default_rng(17)
    rest = np.cumsum(rng.normal(size=(22, 3))*.08, 0).astype(np.float32)
    joint = rest + rng.normal(size=(22, 3)).astype(np.float32)*.016
    tips = rng.normal(size=(2, 16, 3)).astype(np.float32)*.05
    return rest, joint, tips


class ContactTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.rigs = dummy()

    def test_both_rebased_rigs(self):
        layer = Plane(*self.rigs)
        q = expmap(torch.randn(2, 11, 22, 3)*.4)
        h = torch.randn(2, 11)
        a, up, fingers = layer.arms(q, h)
        lower = layer.lower(q, h)
        for i, rest in enumerate(self.rigs[:2]):
            x = np.zeros((22, 3))
            x[:, 1] = h.flatten().numpy() + self.rigs[0][0, 1] - rest[0, 1]
            actual, glob = forward_kinematics(q.flatten(0, 1).numpy(), rest, PARENTS, x)
            for slot, k in enumerate((13, 16, 18, 20)):
                np.testing.assert_allclose(a[..., slot, i].reshape(-1, 2), actual[:, k:k+2, 1], atol=2e-6)
                np.testing.assert_allclose(up[..., slot, :].reshape(-1, 2, 3), glob[:, k:k+2, 1], atol=2e-6)
            for slot, k in enumerate((1, 4, 7, 10)):
                np.testing.assert_allclose(lower[..., slot, i].reshape(-1, 2), actual[:, k:k+2, 1], atol=2e-6)
        lowest = actual[:, 20:22, 1] + np.einsum("tij,inj->tin", glob[:, 20:22, 1], self.rigs[-1]).min(-1)
        np.testing.assert_allclose(fingers.reshape(-1, 2), lowest, atol=2e-6)

    def test_exponential_at_zero_and_threshold(self):
        axes = torch.zeros(3, 22, 3)
        axes[1, :, 2] = np.deg2rad(17.)
        axes[2, :, 2] = np.deg2rad(36.)
        q = expmap(axes.requires_grad_())
        step = excess_rate(q[None])
        self.assertTrue(torch.equal(q[0], torch.eye(3).expand(22, 3, 3)))
        self.assertTrue(step[:, 0].eq(0).all() and step[:, 1].gt(0).all())
        step.sum().backward()
        self.assertTrue(torch.isfinite(axes.grad).all())

    def test_floor_derivative_and_mask(self):
        y = torch.tensor([-.12, -.02, .04, .07], requires_grad=True)
        val = joint_hinge(y, .02, torch.tensor([True, False, True, True]))
        val.backward()
        self.assertLess(y.grad[0].item(), 0.)
        self.assertTrue(y.grad[1:].eq(0).all())

    def test_velocity_condition_and_fk(self):
        net = ContactVelocity(self.rigs)
        x = torch.randn(4, 91, 201)
        original = x.clone()
        kind = torch.tensor([CHANGE, QUIET, EXPRESS, GENERIC])
        y = net(x, kind)
        self.assertTrue(torch.equal(x, original) and torch.equal(y[3], x[3, 1:]))
        self.assertTrue(torch.equal(x[1:3, 1:, :3], y[1:3, :, :3]))
        q = rot(y).detach()
        self.assertLess((torch.linalg.det(q)-1.).abs().max(), 1.e-5)
        torch.testing.assert_close(q[1:3, :, :16], rot(x[1:3, 1:])[:, :, :16], atol=5.e-6, rtol=1.e-4)
        self.assertTrue(y[:3, :, 135:138].eq(0).all())
        loss, values = objective(net, x, kind)
        self.assertTrue(torch.isfinite(loss) and all(torch.isfinite(v) for v in values.values()))
        loss.backward()
        self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all() for w in net.parameters()))

    def test_full_body_spike_is_local_to_example(self):
        model = ContactVelocity(self.rigs)
        x = torch.randn(2, 181, 201)
        kinds = torch.tensor([CHANGE, EXPRESS])
        out = model(x, kinds)
        x[1] *= 10.
        torch.testing.assert_close(out[0], model(x, kinds)[0], atol=0., rtol=0.)


class ClauseTests(unittest.TestCase):
    def test_terse_and_full(self):
        from round6.text import STAND, instruction
        for suffix in ("stands back up", "gets to their feet", "rises to standing",
                       "comes to a standing position", "gets back up and stays upright"):
            a = instruction("A person "+suffix+".", 2)
            self.assertEqual((a.kind, a.body, a.order), (CHANGE, STAND, 0))
        for item in ("A person slowly rises from the ground.", "A person gets up and walks away.",
                     "A person rises from a chair.", "A person stands up twice."):
            self.assertEqual(instruction(item, 2).text, item)
        self.assertEqual(instruction("A person stands up.", 1).text, "A person stands up.")

    def test_controlled_exclusion(self):
        from round6.text import instruction
        for side, other in (("left", "right"), ("right", "left")):
            s = "A person waves the "+side+" hand"
            for suffix in (" without standing up", ", not the "+other+" hand"):
                a = instruction(s+suffix+".", 2)
                self.assertEqual((a.kind, a.text, a.guide), (EXPRESS, s+".", True))
        for bad in ("A person does not wave their hand.", "A person waves the left hand, not the left hand.",
                    "A person waves the right arm, not the left hand.", "A person is ready to get up."):
            self.assertEqual(instruction(bad, 2).text, bad)
        self.assertEqual(instruction("A person doesn't get up.", 2).kind, QUIET)
        self.assertNotEqual(instruction("A person nods without standing up.", 2).kind, CHANGE)

    def test_two_orders(self):
        from round6.text import instruction, STAND
        for s, sign in [("A person waves their right hand, then rises.", -1),
                        ("A person gets up, then waves their left hand while standing.", 1)]:
            item = instruction(s, 2)
            self.assertEqual((item.order, item.body, item.kind), (sign, STAND, CHANGE))
            self.assertIn("right" if sign < 0 else "left", item.text)
        self.assertEqual(instruction("A person never waves, then stands up.", 2).order, 0)
        self.assertEqual(instruction("They stand up, then walk away, then turn.", 2).order, 0)

    def test_phase_motion(self):
        from round6.stages import schedule
        history = torch.zeros(3, 1, 201)
        x = torch.zeros(3, 180, 201)
        x[..., 1] = torch.linspace(0., 1., 180).mul(3).clamp_max(1.)
        g = torch.ones(3, 180, 60)
        y = schedule(x, history, torch.tensor([-1, 1, 0]), torch.full((3,), 180), g, g)
        self.assertTrue(y[0,:32,1].eq(0.).all() and y[0, :32, 75].gt(.99).all())
        self.assertTrue(y[1,:32,75].eq(0.).all() and y[1,120:,75].gt(.99).all())
        self.assertTrue(torch.equal(y[2],x[2]) and torch.equal(y[1,:,:75], x[1,:,:75]))

    def test_no_padding_leak(self):
        from round6.stages import terminal
        head = ContactVelocity(dummy()).eval()
        x = torch.randn(2, 340, 201)
        update = torch.randn_like(x)
        valid = torch.arange(360)[None] < torch.tensor([110, 200])[:, None]
        clean = torch.randn(2, 20, 201)
        flags = [torch.tensor([[f], [f]]) for f in (1,0,0)]
        cache = (None, None, None, *flags)
        guide = (torch.randn(2,340,60), torch.rand(2,340,60))
        args = (clean,valid,cache,guide,torch.tensor([0,0]),torch.zeros(201),
                torch.ones(201),torch.ones(201,dtype=torch.bool))
        a = terminal(head,x,update,*args)
        x[0, 90:] *= 300.
        b = terminal(head,x,update,*args)
        self.assertTrue(torch.equal(a,b) and torch.equal(a[0,90:],update[0,90:]))


    def test_preserve_settled_tail(self):
        from round6.stages import schedule
        x = torch.randn(4, 180, 201)
        before = torch.tensor([-1, -1, 0, 1])
        n = torch.tensor([90, 180, 180, 90])
        active = torch.zeros_like(x[..., 75:135])
        y = schedule(x, x[:, :1], before, n, active, active)
        for i, size in enumerate(n.tolist()):
            self.assertTrue(torch.equal(y[i, size-1], x[i, size-1]))
            if i >= 2:
                self.assertTrue(torch.equal(y[i, :size], x[i, :size]))
            else:
                self.assertTrue(y[i, :size//3].eq(x[i, :1]).all())

    def test_horizontal_constraint_scope(self):
        from round6.reach import horizontal_constraint
        from round4.geometry import relative
        head = ContactVelocity(dummy())
        x = torch.randn(3, 90, 201)
        kinds = torch.tensor([CHANGE, EXPRESS, QUIET])
        y = head(torch.cat((x[:, :1], x), 1), kinds)
        z = horizontal_constraint(x, y, kinds, head.plane.rest)
        self.assertTrue(torch.equal(z[[0,2]], y[[0,2]]))
        self.assertTrue(torch.equal(y[1,:,:99], z[1,:,:99]))
        self.assertTrue(torch.equal(y[1,:,123:135], z[1,:,123:135]))
        torch.testing.assert_close(relative(z, head.plane.rest), z[...,135:])


class ProjectionTests(unittest.TestCase):
    def test_quarter_cycle_keeps_amplitude(self):
        from round6.probe import align
        guide = torch.arange(40)[None,:,None].expand(3,40,60).float()
        y = align(guide)
        self.assertEqual(y.shape,guide.shape)
        self.assertTrue(torch.equal(y[:,:-8],guide[:,8:]) and y[:,-8:].eq(39).all())

    def test_bounded_leaf_rotation(self):
        from round6.palm import window
        torch.manual_seed(41)
        plane = Plane(*dummy())
        x = torch.randn(4,180,201)
        mask = torch.tensor([QUIET, EXPRESS, CHANGE, GENERIC])
        prev = x[:,:1].clone()
        sizes = torch.tensor([90,90,180,180])
        y = window(x,prev,mask,plane,sizes)
        self.assertTrue(torch.equal(x[..., :123], y[..., :123]))
        self.assertTrue(torch.equal(x[...,135:], y[...,135:]))
        self.assertTrue(torch.equal(x[2:],y[2:]) and torch.equal(x[:2,90:],y[:2,90:]))
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue((rot(y[0,:90])[:,20:]-rot(prev[0])[:,20:]).square().sum((-2,-1)).max()<.34)
        x[1,90:] *= 200.
        self.assertTrue(torch.equal(y[1,:90],window(x,prev,mask,plane,sizes)[1,:90]))

    def test_stop_decision_on_one_failure(self):
        from round6.decision import criteria
        ok = dict(passed=200, over740=0)
        primary = dict(express=ok, rise=ok, hold=ok, side=76, seam=600, bitwise=160,
                       no_history=110, daily=56)
        raw = dict(primary=primary,swap=dict(primary),crossover=dict(r6back=dict(passed=18)))
        score = dict(continuous_success=200)
        stats = dict(hold=score,rise=score,express=score,seam=600,wrist=dict(rise=2),side=74)
        exported = dict(native=stats,normalized=stats)
        latency = dict(latency_ms=[330.])
        rates = dict.fromkeys(("0_hot","0_cold"),latency)
        spec = (raw,exported,rates,rates,dict(all=dict(low=5),rise=dict(wrist=2)),
                dict(all=dict(low=6)),dict(parts=dict(hand=5)),dict(parts=dict(hand=6)))
        self.assertTrue(all(criteria(*spec).values()))
        raw["swap"]["side"] = 75
        self.assertEqual([k for k,v in criteria(*spec).items() if not v],["swap.side"])


class SpeedBudgetTests(unittest.TestCase):
    def test_fixed_initial_and_two_free_points(self):
        from round6.rate_budget import bound
        trace = np.array([[0., 0.], [3., 0.], [3., 2.], [3., -2.]])
        fit, error, length = bound(trace, [1., 1.], 1.)
        np.testing.assert_array_equal(fit[0], trace[0])
        self.assertAlmostEqual(error, 2.)
        self.assertAlmostEqual(length, 9.)
        self.assertLessEqual(np.abs(np.diff(fit, axis=0)).max(), 1.+1.e-8)
        self.assertAlmostEqual(bound(trace[:,1:], [1.], 1.)[1], 1.5)

    def test_minimum_uniform_change_against_all_pairs(self):
        from round6.rate_budget import bound
        rng = np.random.default_rng(43)
        for _ in range(12):
            q = rng.normal(size=(30, 7))
            caps = rng.uniform(.1, 20., 7)
            y, delta, _ = bound(q, caps, 30)
            gap = np.abs(np.arange(30)[:,None]-np.arange(30))
            violation = np.abs(q[:,None]-q[None,:])-gap[...,None]*caps/30
            expected = max(violation.max()/2., violation[0].max())
            self.assertAlmostEqual(expected, delta)
            self.assertAlmostEqual(np.abs(q-y).max(), delta)
            self.assertTrue(np.all(y <= q.max(axis=0)+1.e-8) and np.all(y >= q.min(axis=0)-1.e-8))

    def test_speed_bound_rejects_bad_input(self):
        from round6.rate_budget import bound
        for q, caps, fps in (([[0.], [0.]], [0.], 30), ([[np.nan], [0.]], [1.], 30),
                             ([[1.]], [1.], 30), ([[0.], [1.]], [1.], 0)):
            with self.assertRaises((ValueError, RuntimeError, AssertionError)):
                bound(q, caps, fps)
