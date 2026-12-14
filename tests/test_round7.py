"""CPU tests with synthetic motions only. No private checkpoints or body assets."""
import os
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from round1.codec import PARENTS, forward_kinematics
from round3.intent import CHANGE, EXPRESS, QUIET
from round4.geometry import relative
from round6.plane import expmap, rot
from round7.natural import NaturalFlow, embedding
from round7.sole import Sole


def rig():
    rest = np.zeros((22,3),np.float32)
    rest[1:3] = [[.08,-.05,0.],[-.08,-.05,0.]]
    rest[4:6] = rest[1:3]+[0.,-.36,0.]
    rest[7:9] = rest[4:6]+[0.,-.37,-.01]
    rest[10:12] = rest[7:9]+[0.,-.07,.15]
    leg = np.stack([rest[k:k+2]-rest[PARENTS[k:k+2]] for k in (1,4,7)])
    rng = np.random.default_rng(12345)
    verts = rng.standard_normal((2,55,3))*.015 + rest[7:9,None]
    verts[:,:,1] -= .065
    b = rng.random((2,55,1))
    cloud = np.concatenate([(1.-b)*(verts-rest[7:9,None])+b*(rest[10:12,None]-rest[7:9,None]),
                             b*(verts-rest[10:12,None])],-1).transpose(0,2,1)
    return rest, Sole((rest,leg,cloud)), verts,b


def fake_motion(n=48):
    x = torch.zeros((2,n,201))
    x[...,1] = .811
    x[...,3:135] = torch.tensor([1.,0.,0.,1.,0.,0.]).repeat(22)
    return x


class Foot(TestCase):
    def setUp(self):
        torch.manual_seed(2)
        self.rest,self.sole,self.vertices,self.w = rig()

    def test_all_vertices_equal_independent_blend(self):
        q = expmap(torch.randn(2,16,22,3)*.75)
        root = torch.randn(2,16,3)
        y = self.sole.measure(q,root[...,1])[0]
        j,r = forward_kinematics(q.flatten(0,1).numpy(),self.rest,PARENTS,root.flatten(0,1).numpy())
        def world(i):
            loc = self.vertices-self.rest[i:i+2,None]
            return np.einsum("isj,visj->vis",loc,np.broadcast_to(
                r[:,i:i+2,None,1],(32,2,55,3)))+j[:,i:i+2,None,1]
        expected = ((1.-self.w[...,0])*world(7)+self.w[...,0]*world(10)).min(-1)
        np.testing.assert_allclose(y.flatten(0,1),expected,atol=2e-6)

    def test_counter_rotation(self):
        q = expmap(torch.randn(2,24,22,3)*.8)
        _,up,lever,_ = self.sole.measure(q,torch.zeros(2,24))
        corr = self.sole.adjust(q,up,lever,torch.ones(2,24,2)*.04)
        def feet(r):
            return r[...,1:3,:,:] @ r[...,4:6,:,:] @ r[...,7:9,:,:]
        torch.testing.assert_close(feet(corr),feet(q),atol=1.e-6,rtol=1.e-5)
        self.assertFalse(torch.equal(q,corr))
        torch.testing.assert_close(corr[...,9:,:,:],q[...,9:,:,:],rtol=0.,atol=0.)

    def test_negative_surface_and_no_horizontal_root_bias(self):
        x = fake_motion()
        out = self.sole.project(x,torch.tensor([48,48]))
        low = self.sole.measure(rot(x),x[...,1])[0]
        improved = self.sole.measure(rot(out),out[...,1])[0]
        self.assertTrue(torch.all(improved>low))
        self.assertTrue(torch.all(improved[:,8:]>=-.01))
        self.assertTrue(torch.equal(out[...,[0,2]],x[...,[0,2]]))
        torch.testing.assert_close(out[...,135:],relative(out,self.sole.rest))

    def test_masked_tail_and_batch_independence(self):
        x = fake_motion()
        n = torch.tensor([21,48])
        a = self.sole.project(x,n)
        x[0,21:]=torch.randn_like(x[0,21:])
        x[1] = torch.randn_like(x[1])
        b = self.sole.project(x,n)
        self.assertTrue(torch.equal(a[0,:21],b[0,:21]))
        self.assertTrue(torch.equal(b[0,21:],x[0,21:]))

    def test_correct_float_has_no_change(self):
        x = fake_motion()
        x[...,1]=1.05
        out = self.sole.project(x,torch.tensor([48,48]))
        torch.testing.assert_close(x[...,:135],out[...,:135])


class Flow(TestCase):
    def setUp(self):
        torch.manual_seed(60)
        self.net = NaturalFlow(4,width=24)
        self.s = torch.randn(4,1,768)
        self.w = torch.nn.functional.normalize(torch.randn(4,768),dim=-1)
        self.net.keys.copy_(embedding(self.s,self.w))
        self.net.parts.copy_(torch.rand(4,10))

    def test_language_lookup_and_unseen(self):
        a, m, trust = self.net.encode(self.s,self.w)
        torch.testing.assert_close(m,self.net.parts)
        _, _, nc = self.net.encode(-self.s,-self.w)
        self.assertTrue(torch.all(nc<trust))
        self.assertFalse(torch.equal(a[0],a[1]))

    def test_flow_responds_to_noise_and_timestep(self):
        a,m,_=self.net.encode(self.s,self.w)
        x = torch.randn(4,75,60)
        valid = torch.ones(4,75,dtype=torch.bool)
        first = self.net(x,torch.zeros(4),a,m,valid)
        other = self.net(x,.5*torch.ones(4),a,m,valid)
        self.assertFalse(torch.equal(first,other))
        self.assertFalse(torch.equal(first,self.net(-x,torch.zeros(4),a,m,valid)))
        first.square().mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in self.net.parameters()))

    def test_masked_future_does_not_cross_into_valid(self):
        a,m,_ = self.net.encode(self.s,self.w)
        x = torch.randn(4,75,60)
        valid = torch.arange(75)[None]<torch.tensor([[35],[46],[62],[74]])
        t = torch.rand(4)
        y = self.net(x,t,a,m,valid)
        x[~valid] = torch.randn_like(x[~valid])*50.
        other = self.net(x,t,a,m,valid)
        torch.testing.assert_close(y[valid],other[valid],atol=0.,rtol=0.)


class Traffic(TestCase):
    def setUp(self):
        e = patch.dict(os.environ,{k:"/tmp" for k in ("Q","CB","D272","W","R3_TRAIN")})
        e.start()
        self.addCleanup(e.stop)

    def test_no_compound_order_or_action_vocabulary(self):
        from round7.field import parse
        j = np.zeros((20,22,3))
        j[:,0,1]=.12
        j[:,15,1]=.5
        order = "A person stands up, then performs a salute."
        self.assertEqual(parse(order,j).text,order)
        self.assertFalse(hasattr(parse(order,j),"order"))
        for s in ("signs a greeting", "raises the right forearm", "mimes playing a flute"):
            self.assertEqual(parse("A person "+s+".",j).kind,EXPRESS)
        self.assertEqual(parse("A person gets up from the floor.",j).kind,CHANGE)
        self.assertEqual(parse("A person stays still.",j).kind,QUIET)
        j[:,0,1]=.96
        self.assertEqual(parse("A person touches their cheek.",j).state,1)
        self.assertEqual(parse("A person touches their cheek.",j).kind,EXPRESS)

    def test_observed_height_includes_short_calls(self):
        from round7.worker import anchored_translation
        prefix = np.zeros((20,201))
        study = np.zeros((22,3))
        display = study+.02
        for n in (75,90,180):
            y = np.zeros((20+n,3))
            y[:,1] = .37
            xyz,m = anchored_translation(y,prefix,study,display,np.zeros(len(y)))
            self.assertAlmostEqual(m["shift_m"],.39)
            np.testing.assert_allclose(xyz[:,1],-.02)
            self.assertEqual(xyz.shape,(n,3))
        with self.assertRaises(ValueError):
            anchored_translation(y,prefix,study,display,np.zeros(20))

    def test_clap_metric_no_false_repeats_on_exit(self):
        from round7.protocol import cadence
        x = np.zeros((75,22,3))
        x[:,20,0] = np.interp(np.arange(75),[0,23,55,74],[.44,.12,.13,.48])
        q = np.broadcast_to(np.eye(3),(75,22,3,3))
        a = cadence(x,q)
        self.assertEqual(a["closures"],1)
        self.assertFalse(a["intervals_s"])
        x[:,20,0] = np.interp(np.arange(75),[0,15,23,30,70],[.4,.1,.27,.1,.35])
        a=cadence(x,q)
        self.assertEqual(a["closures"],2)
        self.assertAlmostEqual(a["intervals_s"][0],.5,delta=.04)

class Dynamics(TestCase):
    def setUp(self):
        e=patch.dict(os.environ,{k:"/tmp" for k in ("Q","CB","D272","W","R3_TRAIN")})
        e.start()
        self.addCleanup(e.stop)
        torch.manual_seed(82)

    def test_strictly_local_moments(self):
        from round7.kinetic import discrepancy, features
        y=torch.randn(4,48,60,requires_grad=True)
        target=torch.randn_like(y)
        valid=torch.arange(48)[None]<torch.tensor([[28],[32],[29],[37]])
        rest=torch.randn(22,3)
        m=torch.tensor([0.,1.,0.,0.,1.,0.,1.,0.,1.,0.]).expand(4,10)
        val=discrepancy(y,target,valid,m,rest)
        self.assertTrue(torch.isfinite(val) and val>0)
        val.backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        allowed=valid[:,:,None] & m.repeat_interleave(6,1)[:,None].bool()
        self.assertTrue(torch.equal(y.grad[~allowed],torch.zeros_like(y.grad[~allowed])))
        self.assertTrue((y.grad[allowed]!=0).any())
        x=torch.where(allowed,y,torch.randn_like(y))
        torch.testing.assert_close(val,discrepancy(x,target,valid,m,rest))
        # No clean target is required to have the same phase as the model.
        self.assertEqual(0.,float(discrepancy(y,y.detach(),valid,m,rest)))
        self.assertEqual(32,features(x,m,rest)[0].shape[-1])

    def test_empirical_loss_ignores_group_permutation(self):
        from round7.kinetic import discrepancy
        x=torch.randn(8,48,60)
        m=torch.ones(8,10)
        rest=torch.randn(22,3)
        ok=torch.ones(8,48,dtype=torch.bool)
        same=x[[3,0,1,2,7,6,4,5]]
        self.assertEqual(float(discrepancy(x,same,ok,m,rest)),0.)
        self.assertGreater(float(discrepancy(x,same.roll(4,0),ok,m,rest)),0.)

    def test_held_decision(self):
        from round7.probe import checks
        base=dict(local_hits=50,over740=1,clap=dict(intervals_s=[.2,.95,1.8],repeat=31))
        now=dict(local_hits=51,over740=2,clap=dict(intervals_s=[.15,.68,1.2],
                 repeat=29,excursion_cm=[7.,12.,29.]))
        real=dict(intervals_s=[.2,.44,.95],excursion_cm=[5.,11.,22.])
        self.assertTrue(all(checks(base,now,real).values()))
        self.assertFalse(checks(base,dict(now,local_hits=49),real)["hits"])
        self.assertFalse(checks(base,dict(now,over740=9),real)["speed"])
        now["clap"]["intervals_s"]=None
        self.assertFalse(checks(base,now,real)["frequency"])

    def test_ci_uses_independent_original_source(self):
        from round7.compare import pair_ci
        rows=[dict(case_id=str(i),group=str(i//5),prefix_id=str(i),condition="express")
              for i in range(40)]
        previous={str(i):dict(continuous_success=False) for i in range(40)}
        updated={str(i):dict(continuous_success=True) for i in range(40)}
        d=pair_ci(rows,previous,updated)
        self.assertEqual((d["clusters"],d["pp"],d["ci"]),(8,100.,[100.,100.]))
        with self.assertRaises(ValueError):
            pair_ci(rows[:10],previous,updated)

    def test_genuine_turn_hash(self):
        from round7.compare import multi
        from round7.loopback import fingerprint
        old=np.ones((20,201),np.float32)
        new=old.copy()
        self.assertEqual(fingerprint(new),fingerprint(old.astype("float64")))
        new[19,5]=.3
        self.assertNotEqual(fingerprint(old),fingerprint(new))
        series=[]
        for i in range(48):
            for j in range(2):
                series.append(dict(chain=f"chain-{i//16}-{i}",case_id=f"{i}-{j}",turn=j+1))
        meta={"0-0":dict(tail_hash=fingerprint(old)),
              "0-1":dict(previous="0-0",input_hash=fingerprint(new))}
        with self.assertRaisesRegex(ValueError,"closed loop"):
            multi(series,{},meta)

    def test_separate_native_and_normalized_score(self):
        from round7.protocol import proximity
        x=np.zeros((40,22,3))
        q=np.broadcast_to(np.eye(3),(40,22,3,3))
        # A raised head-height right wrist with no motion cannot pass a salute.
        x[:,21]=[-.08,.06,.06]
        self.assertFalse(proximity(x,q,"salute"))
        x[:12,21]=[.1,-.48,.0]
        self.assertTrue(proximity(x,q,"salute"))
        x[12:,21]=[.1,.06,.06]
        self.assertFalse(proximity(x,q,"salute"))

    def test_matched_arms_only_replace_paired_slot(self):
        from types import SimpleNamespace
        from round7.source_trial import Matched, VERBS
        bins={(kind,k):list(range(start,start+8))
              for kind,start in (("real",0),("paired",100)) for k in VERBS}
        data=SimpleNamespace(bins=bins)
        a,b=(Matched(data,342,arm) for arm in ("replay","donors"))
        for _ in range(4):
            for key in VERBS:
                real,paired=bins["real",key],bins["paired",key]
                observed=a.choice(real,3,replace=False)
                np.testing.assert_array_equal(observed,b.choice(real,3,replace=False))
                self.assertIn(a.choice(paired),paired)
                change=b.choice(paired)
                self.assertIn(change,real)
                self.assertNotIn(change,observed)
            np.testing.assert_array_equal(a.choice(24,6),b.choice(24,6))

    def test_unmatched_real_block_is_rejected(self):
        from types import SimpleNamespace
        from round7.source_trial import Matched, VERBS
        bins={(kind,k):list(range(8)) for k in VERBS for kind in ("real","paired")}
        sampler=Matched(SimpleNamespace(bins=bins),445,"donors")
        k1,k2=list(VERBS)[:2]
        sampler.choice(bins["real",k1],3,replace=False)
        with self.assertRaisesRegex(ValueError,"unmatched block"):
            sampler.choice(bins["paired",k2])
