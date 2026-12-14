"""Synthetic guards for support transfer. No GPU, private text file or weights required."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from round1.codec import PARENTS
from round3.intent import CHANGE, EXPRESS, QUIET
from round6.plane import expmap
from round12.plan import SIT, RISE
from round13.attitude import values, centre
from round13.balance import swing, stand
from round13.body import Body
from round13.route import parse, keep_direction, STAND, FLOOR, STAY, ASCEND, DESCEND, FREE
from round13.transfer import entry, pace, residual, smooth_transfer, supported_gap


def joints(hip):
    j = np.zeros((20, 22, 3))
    j[:, 0, 1] = hip
    j[:, 15, 1] = hip+.56
    j[:, [4, 5], 1] = .22
    return j


class Plans(unittest.TestCase):
    def test_matrix(self):
        for text in (*SIT, "Please sit down.", "A person gets seated on the floor."):
            p = parse(text, joints(.94))
            self.assertEqual((p.state, p.direction, p.kind, p.target), (STAND, DESCEND, CHANGE, FLOOR))
            self.assertEqual(p.text, text)
            self.assertTrue(keep_direction(p))
            p = parse(text, joints(.14))
            self.assertEqual((p.direction, p.target, p.redundant), (STAY, FLOOR, True))

    def test_up(self):
        for phrase in (RISE, "Stand up.", "A person rises.", "They return to standing.",
                       "He slowly rises from a seated position.", "She gets back on her feet."):
            p = parse(phrase, joints(.12))
            self.assertEqual((p.state, p.kind, p.direction, p.target), (FLOOR, CHANGE, ASCEND, STAND))
            q = parse(phrase, joints(.86))
            self.assertEqual((q.state, q.direction, q.redundant, q.target), (STAND, STAY, True, STAND))
        self.assertEqual(parse(RISE, joints(.90)).kind, QUIET)
        self.assertEqual(parse("Stand up and stretch.", joints(.92)).kind, EXPRESS)

    def test_negative(self):
        for text in ("Don't sit down.", "They prepare to sit down.", "She does not stand up.",
                     "Without getting up, she leans back.", "His hand rises slowly.",
                     "Both feet rise.", "A person is ready to get up."):
            for y in (.12, .92):
                q = parse(text, joints(y))
                self.assertNotIn(q.direction, (ASCEND, DESCEND), text)

    def test_no_imagined_support(self):
        for text in ("Sit on a bench.", "He sits down on a chair.", "She sits on the couch."):
            self.assertEqual(parse(text, joints(.9)).direction, FREE)
        self.assertNotIn(parse("Get up.", joints(.5)).direction, (ASCEND, DESCEND))
        for y in (.14, .88):
            self.assertEqual(parse("Sit down and then stand up.", joints(y)).direction, FREE)

    def test_turn(self):
        self.assertFalse(keep_direction(parse("Sit down while turning around.", joints(.9))))
        self.assertTrue(keep_direction(parse("Get up without turning.", joints(.12))))
        self.assertFalse(keep_direction(parse("Get up and rotate to the left.", joints(.16))))

    def test_no_gesture_dependency(self):
        for y in (.15, .94):
            a = parse("A person moves both arms rhythmically.", joints(y))
            b = parse("The shoulders rise.", joints(y))
            self.assertEqual((a.direction, b.direction), (STAY, STAY))
            self.assertEqual((a.kind, b.kind), (EXPRESS, EXPRESS))

    def test_empty(self):
        with self.assertRaises(ValueError):
            parse(" ", joints(.20))


def synthetic():
    # Shortened toy rig. FK and surface tables built independently of production assets.
    offset = np.zeros((22,3))
    for k in (1,2):
        offset[k] = [.08 if k==1 else -.08, -.08, 0.]
        offset[k+3] = [0., -.40, .02]
        offset[k+6] = [0., -.36, -.02]
        offset[k+9] = [0., -.05, .09]
    offset[[3,6,9,12,15], 1] = [.13,.14,.14,.12,.14]
    offset[16:18] = [[.2,0.,0.],[-.2,0.,0.]]
    path = np.zeros((22,22,3))
    for i, parent in enumerate(PARENTS[1:],1):
        path[i] = path[parent]
        path[i, parent] += offset[i]
    fk = path.reshape(22,66).T
    columns = fk[:,[10,11,0,4,20,21]]
    return offset, fk, columns, (1,)*6


def body():
    with patch("round13.body.tables", side_effect=synthetic):
        return Body()


def unit(batch=1, n=60):
    return torch.eye(3).expand(batch,n,22,3,3).clone()


class Equilibrium(unittest.TestCase):
    def test_antipodal(self):
        a = torch.tensor([[1.,0,0],[0,1.,0],[1.,1.,1.],[.1,.2,.3]])
        for b in (-a, a, a.roll(1,0)):
            q = expmap(swing(a,b))
            self.assertTrue(torch.isfinite(q).all())
            norm = lambda v: torch.nn.functional.normalize(v,dim=-1)
            torch.testing.assert_close((q@norm(a)[...,None]).squeeze(-1), norm(b), atol=2.e-6, rtol=0.)

    def test_tree(self):
        b = body()
        q = expmap(torch.randn((2, 18, 22, 3), generator=torch.Generator().manual_seed(13))*.35)
        r = b.world(q)
        j = b.relative(r)
        off = b.rest
        for i,k in enumerate(PARENTS[1:],1):
            torch.testing.assert_close(r[:,:,i], r[:,:,k]@q[:,:,i])
            torch.testing.assert_close(j[:,:,i]-j[:,:,k], r[:,:,k]@off[i])
        torch.testing.assert_close(b.low(r)[..., :2], j[:,:,10:12,1])

    def test_signs_and_mass(self):
        b = body()
        q = unit(1, 2)
        q[0,:,0] = expmap(torch.tensor([[0.,0.,-.2],[.2,0.,0.]]))
        j = b.relative(b.world(q))[0].numpy().astype(float)
        x = values(j, q[0].numpy())
        self.assertAlmostEqual(x[0,0], np.rad2deg(.2), places=4)
        self.assertAlmostEqual(x[1,1], np.rad2deg(.2), places=4)
        np.testing.assert_allclose(centre(j+2.)-centre(j), 2., atol=1.e-6)
        np.testing.assert_allclose(values(j+2., q[0].numpy()), x, atol=2.e-5)

    def test_absolute_correction_and_yaw(self):
        b = body()
        q = unit(2)
        d = expmap(torch.tensor([0.,1.38,0.]))
        q[0,:,0] = expmap(torch.tensor([.11,0.,-.15]))
        q[1,:,0] = d@q[0,:,0]
        pos = torch.tensor([[[0.,.89,0.]]]).repeat(2,1,1)
        a, p = stand(q, q[:,:1], pos, torch.tensor([60,60]), b)
        self.assertLess(float(a[0,-1,0,0,1].abs()), .025)
        torch.testing.assert_close(d@a[0,:,0], a[1,:,0], atol=1.e-5, rtol=1.e-4)
        torch.testing.assert_close(p[0]@d.T, p[1], atol=1.e-5, rtol=1.e-4)
        torch.testing.assert_close(torch.linalg.det(a), torch.ones_like(a[...,0,0]), atol=5.e-5, rtol=1.e-5)
        # World-space ankle orientations, even with the pelvis off-axis.
        torch.testing.assert_close(b.world(a)[:,:,7:9], b.world(q)[:,:,7:9], atol=1.e-5, rtol=1.e-5)
        _, moved = stand(q[:1], q[:1,:1], pos[:1], torch.tensor([60]), b)
        torch.testing.assert_close(moved, p[:1], atol=1.e-5, rtol=0.)


class BoundaryTests(unittest.TestCase):
    def test_temporal_parameter_preserves_endpoint_and_duration(self):
        q = unit(2)
        x = torch.zeros((2,60,201))
        x[:,:,3:135] = q[...,:2].flatten(-3)
        x[:,:22,1] = .84
        x[:,22:29,1] = torch.linspace(.84,.16,7)
        x[:,29:,1] = .16
        a = pace(x,x[:,:1],torch.tensor([40,60]))
        self.assertTrue(torch.isfinite(a).all())
        self.assertTrue((a[:,1:,1]<=a[:,:-1,1]+1.e-6).all())
        self.assertTrue(torch.equal(a[0,39:], x[0,39:]))
        self.assertLess(float(torch.diff(a[1,:,1]).abs().max()),.07)
        self.assertTrue(torch.equal(a[:,-1], x[:,-1]))

    def test_entry_has_finite_range(self):
        base = torch.tensor([[[1.,.2,.5]]])
        x = base+torch.tensor([[[.09,.01,.04]]]).repeat(1,20,1)
        z = entry(x, base, torch.arange(20)[None])
        self.assertLessEqual(float((z[:,0]-base).norm()), .04501)
        torch.testing.assert_close(z[:,2:],x[:,2:])

    def test_fast_rise_not_suppressed(self):
        b = body()
        h = torch.cat((torch.linspace(.14,.95,12), torch.full((6,),.95)))
        x = torch.zeros((1,18,3))
        x[...,1] = h
        q = unit(1,18)
        z = residual(x,q,b,x[:,:1],q[:,:1],torch.arange(18)[None],torch.tensor([True]))
        self.assertTrue(torch.isfinite(z).all())
        self.assertTrue((z[...,1]>=h-1.e-6).all())
        self.assertAlmostEqual(float(z[0,-1,1]),.95,places=5)

    def test_supported_gap_reserves_clearance_and_limits_change(self):
        y = torch.full((5,90,1), .046)
        y[1] = -.02
        y[2] = .004
        y[3] = 0.
        y[3,34] = .08
        y[4,40:45] = -.013
        y[4,64:] = .13
        t = torch.arange(90)[None]
        shift = supported_gap(y, t)
        self.assertEqual(shift.shape, y.shape)
        self.assertTrue(torch.equal(shift[1:4], torch.zeros_like(shift[1:4])))
        self.assertTrue(torch.equal(shift[:,0], torch.zeros_like(shift[:,0])))
        self.assertTrue(bool(((shift>=0.) & (shift<=(y-.005).clamp(0.,.065))).all()))
        self.assertLessEqual(float(shift.diff(dim=1).abs().max()),.010001)
        self.assertAlmostEqual(float(shift[0,40]),.041,places=5)
        self.assertAlmostEqual(float(shift[4,-1]),.065,places=5)

    def test_uncommanded_motion_and_penetration_lift_are_unchanged(self):
        b = body()
        x = torch.zeros((3,60,3))
        x[...,1] = .93
        x[2,:,1] = .82
        q = unit(3)
        args = (x,q,b,x[:,:1],q[:,:1],torch.arange(60)[None],torch.tensor([True,False,False]))
        old = residual(*args)
        new = residual(*args,grounded=torch.tensor([True,False,True]))
        self.assertTrue(torch.equal(new[1:],old[1:]))
        self.assertTrue(torch.equal(new[:,:1],old[:,:1]))
        self.assertTrue(torch.equal(new[...,[0,2]],old[...,[0,2]]))
        self.assertAlmostEqual(float(new[0,-1,1]),.895,places=5)
        self.assertGreater(float(new[2,-1,1]),.82)

    def test_bounded_shoulder_and_no_impact_on_slow_arms(self):
        q = unit(2)
        q[0,23:,16] = expmap(torch.tensor([1.10,0.,0.]))
        q[1,:,17] = expmap(torch.stack((torch.linspace(0,.35,60),torch.zeros(60),torch.zeros(60)),1))
        a = smooth_transfer(q, q[:,:1])
        self.assertTrue(torch.equal(q[1],a[1]))
        self.assertTrue(torch.equal(q[:,:,:13],a[:,:,:13]))
        self.assertTrue(torch.equal(q[:,-1],a[:,-1]))
        self.assertLess(float(torch.diff(a[0,:,16],dim=0).abs().max()),.50)
        torch.testing.assert_close(torch.linalg.det(a), torch.ones_like(a[...,0,0]), atol=5.e-5, rtol=1.e-5)


if __name__=="__main__":
    unittest.main()
