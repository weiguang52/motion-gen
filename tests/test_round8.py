"""CPU-only R8 invariants, with no network, private data, or motion checkpoints."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import torch

from round1.codec import PARENTS,forward_kinematics
from round3.intent import CHANGE,QUIET,EXPRESS
from round4.geometry import relative
from round6.plane import Plane,expmap,rot
from round7.natural import NaturalFlow
from round8.balance import azimuth,retain_heading,support
from round8.bank import distribution
from round8.boundary import alignment
from round8.episode import signature as episode
from round8.fingers import Fingers
from round8.lexical import Lexicon
from round8.quality import agreement,descriptor,reliability,travel_signature
from round8.sustain import signature as sustained


def rig():
    rest=np.zeros((22,3),np.float32)
    for k,h in ((3,.1),(6,.22),(9,.38),(12,.46),(15,.61)):
        rest[k,1]=h
    for k,l,h,z in ((1,.07,-.07,0),(4,.08,-.41,.05),(7,.08,-.77,.01),(10,.08,-.82,.16),
                    (13,.09,.38,0),(16,.16,.36,0),(18,.43,.35,0),(20,.66,.35,0)):
        rest[k:k+2]=[[l,h,z],[-l,h,z]]
    return torch.tensor(rest)


def seq(batch=2,n=90):
    x=torch.zeros(batch,n,201)
    x[...,1]=.84
    x[...,3:135]=torch.tensor([1.,0.,0.,1.,0.,0.]).repeat(22)
    x[...,135:]=relative(x,rig())
    return x


def rotate(x,q):
    y=x.clone()
    y[...,3:135]=q[...,:2].flatten(-3)
    y[...,135:]=relative(y,rig())
    return y


class Calibration(TestCase):
    def test_no_mass_from_normalizing_a_bad_class(self):
        with self.assertRaises(Exception):
            distribution([.5,-.2])
        p,z=distribution([0.]*9)
        self.assertEqual(p,0.)
        self.assertAlmostEqual(z.sum(),1.)
        p,z=distribution([.95,.2,.03])
        self.assertLess(p,1.)
        self.assertGreater(z[0],10*z[1])
        self.assertGreater(z[-1],0.)

    def test_unlabelled_consistency(self):
        rng=np.random.default_rng(743)
        good=rng.normal(size=(11,7))*.02
        rival=rng.normal(size=(11,7))*.02+.3
        v,_,contrast=agreement(good,np.stack([good.mean(0),rival.mean(0)]),rival)
        self.assertGreater(v[0],v[1]+.5)
        self.assertGreater(contrast[0],0.)
        self.assertLess(contrast[1],0.)
        trust,gap=reliability(np.ones(2),np.ones((5,7)),np.stack([np.ones(7),np.zeros(7)]))
        self.assertLess(trust[1],trust[0])
        self.assertGreater(gap[1],gap[0])

    def test_ignore_unobserved_rotations(self):
        x=seq(1)[0,:,75:135].numpy()
        x0=x.copy()
        m=np.array([1,0,0,1,0,0,0,0,0,0],float)
        x[:,~m.repeat(6).astype(bool)]=np.nan
        for get in (descriptor,travel_signature):
            np.testing.assert_allclose(get(x,m,rig().numpy()),get(x0,m,rig().numpy()),atol=1e-6)

    def test_lexical_coverage_has_no_vocabulary_of_actions(self):
        lex=Lexicon(["the token flints","a token tilts","token only"])
        self.assertGreater(lex("Token flint")[0],lex("token flint")[1])
        np.testing.assert_equal(lex("xyzzy"),np.zeros(3))
        np.testing.assert_equal(lex("token token"),lex("token"))

    def test_retrieval_is_batch_local(self):
        from round8.field import Evidence
        ev=Evidence.__new__(Evidence)
        torch.nn.Module.__init__(ev)
        ev.prior=torch.tensor([0.,0.,0.])
        ev.available=torch.tensor([[1.]*10,[0.]*10,[.5]*10])
        ev.observed=torch.tensor([True,True,False])
        f=NaturalFlow(3)
        z=torch.zeros(2,768)
        coverage=torch.tensor([[1.,0.,0.],[0.,1.,0.]])
        a=ev(f,z,z,coverage)
        b=ev(f,z[:1],z[:1],coverage[:1])
        for value,single in zip(a,b):
            torch.testing.assert_close(value[:1],single,atol=1.e-6,rtol=1.e-6)
        self.assertGreater(a[1][0,0].item(),a[1][1,0].item()+.5)

    def test_terms_ignore_tail_and_keep_gradients(self):
        torch.manual_seed(5)
        m=torch.ones(2,10)
        ok=torch.arange(90)[None,:]<torch.tensor([[75],[85]])
        v=seq()[...,75:135]
        x=(v+.05*torch.randn_like(v)).requires_grad_(True)
        for fn in (episode,sustained):
            a,use=fn(x,m,ok,rig())
            b,_=fn(torch.where(ok[...,None],x,v),m,ok,rig())
            torch.testing.assert_close(a,b)
            grad=torch.autograd.grad((a*use[:,None]).sum(),x)[0]
            self.assertTrue(torch.isfinite(grad).all())
            self.assertFalse(grad[~ok].any())
            self.assertGreater(grad.abs().mean().item(),0.)


class Heading(TestCase):
    def test_preserve_deliberate_turn(self):
        plan=SimpleNamespace(text="Stands up without turning.",kind=CHANGE,state=2)
        self.assertTrue(retain_heading(plan))
        plan.text="Gets up and leads with the right leg."
        self.assertTrue(retain_heading(plan))
        for text in ("Gets up and turns left.","Stands up facing right.","Rises then pivots."):
            plan.text=text
            self.assertFalse(retain_heading(plan))
        plan.text="Waves."
        plan.kind=EXPRESS
        self.assertFalse(retain_heading(plan))

    def test_seam_and_heading_wrap(self):
        x=seq(n=91)
        q=rot(x)
        angle=torch.zeros((2,91,3))
        angle[...,1]=torch.linspace(3.,5.85,91)
        q[:,:,0]=expmap(angle)
        z=rotate(x,q)
        pred=z[:,1:]
        n=torch.tensor([75,90])
        u=support(pred,z[:,:1],n,torch.tensor([True,False]),torch.tensor([False,False]),rig())
        self.assertTrue(torch.equal(u[1],pred[1]))
        self.assertTrue(torch.equal(u[0,75:],pred[0,75:]))
        err=azimuth(rot(u)[0,:75,0])-3.
        self.assertLess(torch.atan2(err.sin(),err.cos()).abs().max().item(),.45)
        self.assertTrue(torch.allclose(u[...,135:],relative(u,rig()),atol=2.e-6))

    def test_response_to_movement_keeps_ankle_orientation(self):
        x=seq(n=91)
        q=rot(x)
        axis=torch.zeros((2,91,3))
        axis[0,:,2]=torch.linspace(0.,2.,91)
        q[:,:,17]=expmap(axis)
        z=rotate(x,q)
        u=support(z[:,1:],z[:,:1],torch.tensor([90,90]),torch.zeros(2,dtype=torch.bool),
                  torch.ones(2,dtype=torch.bool),rig())
        a=rot(u)
        self.assertGreater((u[0,:,:3]-z[0,1:,:3]).abs().max().item(),.002)
        self.assertLess((u[0,:,:3]-z[0,1:,:3]).abs().max().item(),.022)
        torch.testing.assert_close(u[1],z[1,1:],atol=1.e-6,rtol=1.e-6)
        ankle=a[:,:,0,None]@a[:,:,1:3]@a[:,:,4:6]@a[:,:,7:9]
        torch.testing.assert_close(ankle,q[:,1:,7:9],atol=2.e-6,rtol=2.e-6)

    def test_zero_or_contact_history_not_released(self):
        x=seq()
        p=x[:,:1].clone()
        p[...,135+20*3+1]=-.32
        m=torch.zeros(2,60)
        m[0,12:18]=1.
        y=alignment(x,p,torch.tensor([90,85]),m,x[0,0])
        torch.testing.assert_close(y,x)


class HandEnvelope(TestCase):
    def setUp(self):
        rng=np.random.default_rng(9)
        rest=rig().numpy()
        cloud=rng.normal(size=(2,3,50)).astype("float32")*.02
        cloud[:,0]+=[[.1],[-.1]]
        self.pts=cloud
        self.h=Fingers((cloud,rest[18:20]-rest[16:18],rest[20:22]-rest[18:20]))
        self.plane=Plane(rest,rest,np.transpose(cloud,(0,2,1)))

    def test_both_full_clouds_match_world_vertices(self):
        torch.manual_seed(77)
        q=expmap(torch.randn(2,17,22,3)*.42)
        tr=torch.randn(2,17,3)
        low,_,_=self.h.measure(q,tr[...,1],self.plane)
        p,r=forward_kinematics(q.flatten(0,1).numpy(),rig().numpy(),PARENTS,
                               tr.flatten(0,1).numpy())
        world=(r[:,20:22]@self.pts)+p[:,20:22,:,None]
        np.testing.assert_allclose(low.flatten(0,1),world[:,:,1].min(-1),atol=1.e-6)

    def test_lift_preserves_root_legs_padding_and_quiet_cap(self):
        x=seq()
        x[:,:,1]=-.38
        h=self.h.project(x,x[:,:1],torch.tensor([75,90]),torch.tensor([EXPRESS,QUIET]),self.plane)
        self.assertTrue(torch.equal(h[:,:,:99],x[:,:,:99]))
        self.assertTrue(torch.equal(h[0,75:],x[0,75:]))
        before=self.h.measure(rot(x),x[...,1],self.plane)[0]
        after=self.h.measure(rot(h),h[...,1],self.plane)[0]
        self.assertGreater((after-before)[:,10:75].mean().item(),.02)
        self.assertLess((rot(h)[1]-rot(x)[1]).square().sum((-2,-1)).max().item(),.28)
        self.assertTrue(torch.isfinite(h).all())


class InitialPrior(TestCase):
    def test_long_and_unobserved_prior_unchanged(self):
        from round8.center import attenuate
        rand = torch.Generator().manual_seed(495)
        x = torch.randn((3,340,201), generator=rand)
        self.assertIs(attenuate(x,180,torch.ones(3,60)), x)
        for n in (20,75,90,135,179):
            self.assertTrue(torch.equal(attenuate(x,n,torch.zeros(3,60)),x))
        with self.assertRaises(Exception):
            attenuate(x,10,torch.zeros(3,60))
        with self.assertRaises(Exception):
            attenuate(x,90,torch.zeros(3,18))

    def test_changes_only_temporal_mean_inside_support(self):
        from round8.center import attenuate
        rand = torch.Generator().manual_seed(512)
        x = torch.randn((3,340,201),generator=rand,dtype=torch.float64)
        before=x.clone()
        conf = torch.rand((3,60),generator=rand,dtype=x.dtype)
        conf[0] = 0.
        conf[:,0] = 0.
        for n,a in ((75,.65),(90,.65),(135,.325)):
            y=attenuate(x,n,conf)
            self.assertTrue(torch.equal(x,before))
            self.assertTrue(torch.equal(y[0],x[0]))
            self.assertTrue(torch.equal(y[:,n:],x[:,n:]))
            self.assertTrue(torch.equal(y[:,:,:76],x[:,:,:76]))
            self.assertTrue(torch.equal(y[:,:,135:],x[:,:,135:]))
            torch.testing.assert_close(y[:,:n].diff(dim=1),x[:,:n].diff(dim=1))
            orig=x[:,:n,75:135].mean(1)
            torch.testing.assert_close(y[:,:n,75:135].mean(1),orig*(1.-conf*a))
            torch.testing.assert_close(attenuate(x[:1],n,conf[:1]),y[:1])
            torch.testing.assert_close(attenuate(x.flip(0),n,conf.flip(0)),y.flip(0))


class SubsetTests(TestCase):
    def test_four_group_subset_uses_omission_range(self):
        from round8.diagnostics import subset_delta
        rows=[dict(case_id=str(i),prefix_id="P"+str(i//4),group="G"+str(i//20))
              for i in range(80)]
        base={r["case_id"]:dict(continuous_success=False) for r in rows}
        after={r["case_id"]:dict(continuous_success=i<20) for i,r in enumerate(rows)}
        result=subset_delta(rows,base,after)
        self.assertEqual(result["clusters"],4)
        self.assertEqual(result["pp"],25.)
        self.assertNotIn("ci",result)
        np.testing.assert_allclose(result["leave_one_out"],[0.,100./3.])
        with self.assertRaises(Exception):
            subset_delta(rows[:-1],base,after)

    def test_eight_independent_sources_keep_original_interval(self):
        from round8.diagnostics import subset_delta
        rows=[dict(case_id=str(i),prefix_id="P"+str(i//5)) for i in range(40)]
        base={r["case_id"]:dict(continuous_success=False) for r in rows}
        after={r["case_id"]:dict(continuous_success=True) for r in rows}
        result=subset_delta(rows,base,after)
        self.assertEqual(result["clusters"],8)
        self.assertEqual(result["ci"],[100.,100.])

    def test_surface_disagreement_can_be_due_to_bone_lengths(self):
        from round5.rig import rebase
        from round1.codec import decode201
        x=seq(1,75)[0].numpy()
        source=rig().numpy()
        target=source.copy()
        target[0]+=[.007,.002,.003]
        target[20,0]+=.027
        y,j=rebase(x,source,target)
        ref=decode201(x,source)["joints"]
        np.testing.assert_allclose(j[:,0],ref[:,0],atol=1.e-6)
        np.testing.assert_array_equal(x[:,3:135],y[:,3:135])
        self.assertGreater(float(np.linalg.norm(j[:,20]-ref[:,20],axis=-1).mean()),.01)


class ShortDiagnostic(TestCase):
    def test_only_truncated_field_is_scaled(self):
        from round8.variance import adjust,width
        span=width(NaturalFlow(4))
        self.assertEqual(span,89)
        x=torch.ones(2,180,60)
        for n in (89,90,180):
            self.assertIs(adjust(x,n,span),x)
        y=adjust(x,60,span)
        torch.testing.assert_close(y[:,:60].square(),x[:,:60]*(60./89))
        torch.testing.assert_close(y[:,60:],x[:,60:])
        with self.assertRaises(Exception):
            adjust(x,0,span)

    def test_reject_higher_speed_or_less_repeat(self):
        from round8.variance import accepted
        a=dict(hit=10,side=6,wave=2,repeat=3,fast=1)
        b=dict(hit=11,side=7,wave=3,repeat=3,fast=1)
        self.assertTrue(accepted(a,b))
        for k,v in (("hit",10),("side",6),("wave",2),("repeat",2),("fast",2)):
            self.assertFalse(accepted(a,{**b,k:v}))

    def test_noise_is_the_pairing_unit(self):
        from round8.stability import delta,SAMPLES
        self.assertEqual(len(set(SAMPLES)),16)
        self.assertFalse(set(SAMPLES)&{s+1 for s in SAMPLES})
        self.assertEqual(delta([1]*16,[5]*16),dict(pp=50.,ci=[50.,50.]))
        self.assertEqual(delta([8]*16,[8]*16),dict(pp=0.,ci=[0.,0.]))

    def test_chain_requires_both_turns(self):
        from round8.stability import aggregate,SAMPLES
        rows=[]
        scores={}
        for s in SAMPLES:
            for j in range(8):
                for step in (1,2):
                    k=f"{s}_{j}_{step}"
                    rows.append(dict(prefix_id=j,case_id=k,chain=f"{j}_{s}",turn=step,seed=s+step-1))
                    scores[k]=dict(continuous_success=j!=step,seam_ok=True,yaw_max_deg=91.*(j==6))
        v=aggregate(rows,scores)
        self.assertEqual(v,dict(chains=96,per_seed=[6]*16,joins=256,wave=112,rise=112,
                                all8=0,none=0,yaw90=16))
        with self.assertRaises(Exception):
            aggregate(rows[1:]+rows[:1],scores)


class SurfaceChecks(TestCase):
    def test_window_requires_every_frame(self):
        from round8.gaps import best_run
        self.assertEqual(best_run([0.,4.,1.,2.,2.,6.],3),(2,2.))
        with self.assertRaises(Exception):
            best_run([6.,2.],3)

    def test_directed_search_matches_dense_distance(self):
        from round8.gaps import distance
        from scipy.spatial import cKDTree
        gen=np.random.default_rng(40)
        x,y=gen.normal(size=(72,3)),gen.normal(size=(99,3))
        dense=np.linalg.norm(x[:,None]-y,axis=-1).min()
        self.assertAlmostEqual(distance(cKDTree(y),x),dense)
        self.assertEqual(distance(cKDTree(x),x),0.)

    def test_crossing_is_not_proximity(self):
        from round8.crossings import intersects
        plane=np.array([[[0.,0,0],[1.,0,0],[0,1.,0]]])
        blade=np.array([[[.2,.2,-.03],[.2,.2,.03],[.2,.7,.05]]])
        self.assertTrue(intersects(plane,blade))
        self.assertTrue(intersects(blade,plane))
        self.assertFalse(intersects(plane,plane.copy()))
        self.assertFalse(intersects(plane,blade+[0.,0.,.03]))
        self.assertFalse(intersects(plane,blade+[.7,.2,0.]))
        self.assertFalse(intersects(plane,blade+[0.,0.,.029999]))
        self.assertFalse(intersects(plane,plane+[0,0,.00001]))

    def test_triangle_against_linear_solver(self):
        from round8.crossings import intersects
        def direct(a,b):
            normal=np.cross(b[1]-b[0],b[2]-b[0])
            height=((a-b[0])@normal)/np.linalg.norm(normal)
            for i in range(3):
                j=(i+1)%3
                if height[i]*height[j]>=0 or min(abs(height[i]),abs(height[j]))<=1.e-5:
                    continue
                matrix=np.column_stack([a[j]-a[i],b[0]-b[1],b[0]-b[2]])
                t,u,v=np.linalg.solve(matrix,b[0]-a[i])
                if 0.<t<1. and min(u,v,1.-u-v)>1.e-5:
                    return True
            return False
        random=np.random.default_rng(425112)
        pairs=random.standard_normal((200,2,3,3))*.09
        for a,b in pairs:
            self.assertEqual(intersects(a[None],b[None]),direct(a,b) or direct(b,a))


class WindowCalibration(TestCase):
    def test_window_distribution(self):
        from round8.window_prior import weights
        x=np.array([[.25,1.],[.75,2.],[.31,1.]])
        w=weights(x,x[0])
        self.assertAlmostEqual(w.sum(),1.)
        self.assertTrue(w[0]>w[2]>w[1])
        np.testing.assert_allclose(weights(x[::-1],x[0]),w[::-1])
        np.testing.assert_allclose(weights(np.ones((4,3)),np.ones(3)),np.full(4,.25))
        with self.assertRaises(Exception):
            weights(np.array([[np.nan]]),np.zeros(1))


class RestartAudit(TestCase):
    def fixture(self,folder,past_delta=0.,data_delta=0.):
        import json
        from round1.codec import sha256
        from round5.clean import digest
        rows=[dict(case_id="dummy",future_frames=12)]
        for again,version in enumerate(("centered","restart")):
            path=folder/version/"r"/"primary"
            (path/"motions").mkdir(parents=True)
            motion=seq(1,12)[0].numpy()
            past=seq(1,20)[0].numpy()
            path_npz=path/"motions"/"dummy.npz"
            past[:,0]+=again*past_delta
            motion[-1,0]+=again*data_delta
            np.savez(path_npz,native=motion,past=past,rest=rig().numpy())
            flags=dict(still=True,seam_ok=True,continuous_success=True)
            changed=dict(flags,continuous_success=not bool(again and data_delta))
            score=dict(normalized=dict(dummy=flags),native=dict(dummy=changed))
            item=dict(eval_set=digest(rows),variant="r",scores=score,sha256=dict(dummy=sha256(path_npz)))
            (path/"serialized.json").write_text(json.dumps(item),encoding="utf8")
        return rows

    def test_offline_restart_units_and_two_separate_rigs(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from round8.restart import differences
        with TemporaryDirectory() as d, patch("round8.restart.root",return_value=Path(d)):
            rows=self.fixture(Path(d),data_delta=.003)
            v=differences("r","primary",rows)
            self.assertEqual(v["same"],0)
            np.testing.assert_allclose(v["mm"],[3.,3.,3.],atol=.001)
            self.assertEqual(v["changed"]["normalized"]["continuous_success"],[])
            self.assertEqual(v["changed"]["native"]["continuous_success"],
                             [dict(case="dummy",old=True,new=False)])
            (Path(d)/"restart/r/primary/motions/dummy.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"changed capture"):
                differences("r","primary",rows)

    def test_restart_rejects_unpaired_first_history(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from round8.restart import differences
        with TemporaryDirectory() as d, patch("round8.restart.root",return_value=Path(d)):
            rows=self.fixture(Path(d),past_delta=.0001)
            with self.assertRaisesRegex(ValueError,"different rig or history"):
                differences("r","primary",rows)


class ContactImages(TestCase):
    def test_back_surface_points_are_geometric_crossings(self):
        from round8.handview import witnesses
        plane=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
        segment=np.array([[[.2,.2,-.3],[.2,.2,.3],[.2,.3,-.3]]])
        hit=witnesses(plane,segment)
        self.assertGreaterEqual(len(hit),2)
        np.testing.assert_allclose(hit[:,2],0.,atol=1.e-9)
        np.testing.assert_allclose(hit[:,0],.2)
        self.assertEqual(witnesses(plane,segment+[0.,0.,.301]).shape,(0,3))

    def test_z_buffer_nearest_surface_with_both_draw_orders(self):
        from round8.handview import raster
        plane=np.array([[1.,1.,0.],[6.,1.,0.],[1.,6.,0.]])
        tri=np.array([[0,1,2]])
        for order in ((1,0),(0,1)):
            image=np.zeros((8,8,3),np.uint8)
            depth=np.full((8,8),-np.inf)
            for i in order:
                raster(image,depth,plane+[0.,0.,i],tri,[(245,85,20),(30,140,240)][i])
            self.assertAlmostEqual(depth[2,2],1.)
            self.assertGreater(image[2,2,2],image[2,2,0])
            self.assertTrue(np.isneginf(depth[7,7]))
