"""CPU checks for the R9 local windows, gradients, surface projection and eligibility."""
import unittest
from unittest.mock import patch
import numpy as np
import torch

from round1.codec import PARENTS,forward_kinematics
from round3.intent import QUIET,EXPRESS,CHANGE,GENERIC
from round4.geometry import relative
from round6.plane import rot,expmap
from round9.windows import evidence,preference
from round9.cycles import dynamics,target,distance
from round9.shape import Correction
from round9.selection import objective
from round8.crossings import intersects


def skeleton():
    a=torch.zeros(22,3)
    a[3,1]=.12
    a[6,1]=.25
    a[9,1]=.43
    a[12,1]=.62
    a[15,1]=.72
    for side,z in enumerate([1.,-1.]):
        for k,length in [(13,.10),(16,.16),(18,.41),(20,.67)]:
            a[k+side]=torch.tensor([z*length,.55,0.])
    return a


def model():
    r=skeleton()
    rig=r-r[9]
    hand=np.array([[.0,.02,.0],[.08,-.025,.035],[.18,.01,.0],[.13,.015,-.05],
                   [.1,-.025,-.04],[.14,.02,.02]],np.float32)
    right=hand.copy()
    right[:,0]*=-1.
    cloud=np.stack((hand.T,right.T))
    head=np.zeros((12,6),np.float32)
    head[8:11]=np.concatenate([np.eye(3)*.09,-np.eye(3)*.09],1)
    head[11]=1.
    with patch("round9.shape.geometry",return_value=(cloud,r[18:20]-r[16:18],r[20:22]-r[18:20])), \
         patch("round9.shape.head_model",return_value=(rig,torch.zeros(3),head)):
        return Correction()


def example(b=4,n=84):
    x=torch.zeros((b,n,201))
    x[...,3:135]=torch.tensor([1.,0.,0.,1.,0.,0.]).repeat(22)
    x[...,135:]=relative(x,skeleton())
    return x


class TrainingWindows(unittest.TestCase):
    def test_stationary_and_uniform(self):
        p=preference(*evidence(np.zeros((156,4)),75))
        np.testing.assert_allclose(p,1./len(p))
        self.assertEqual(len(p),82)
        np.testing.assert_allclose(preference(*evidence(np.ones((75,2)),75)),[1.])

    def test_symmetric_bout(self):
        v=np.zeros((210,3))
        v[72:137,0]=np.sin(np.linspace(0.,6*np.pi,65))*.15
        p=preference(*evidence(v,75))
        self.assertGreater(p[56:82].sum(),.46)
        self.assertTrue((p>0.).all())
        self.assertAlmostEqual(p.sum(),1.)
        np.testing.assert_allclose(preference(*evidence(v[::-1]+3.,75)),p[::-1],atol=1.e-8)
        np.testing.assert_allclose(preference(*evidence(-v,75)),p,atol=1.e-8)

    def test_reject_corrupt(self):
        for a,n in ((np.ones((100,4)),101),(np.full((90,2),np.nan),50)):
            with self.assertRaises(ValueError):
                evidence(a,n)

    def test_physical_derivative_and_padding(self):
        torch.manual_seed(950)
        x=example()[:,:,75:135]+torch.randn(4,84,60)*.025
        m=torch.ones(4,10)
        ok=torch.arange(84)[None,:].expand(4,-1)<71
        a,s=dynamics(x,m,ok,skeleton())
        ref,scale,wt=target(a,s)
        x[:,71:]=19.
        x.requires_grad_(True)
        b,t=dynamics(x,m,ok,skeleton())
        torch.testing.assert_close(a,b)
        z=distance(b,ref,scale,wt)
        z.backward()
        self.assertTrue(torch.isfinite(x.grad).all() and x.grad.abs().sum()>0)
        self.assertFalse(torch.any(x.grad[:,71:]))
        self.assertTrue(torch.equal(s,t))

    def test_masked_arm_does_not_supply_evidence(self):
        x=example()[:,:,75:135]
        m=torch.tensor([[0.,0.,1.,0.,0.,1.,0.,1.,0.,1.]]).expand(4,-1)
        ok=torch.ones((4,x.size(1)),dtype=torch.bool)
        a,s=dynamics(x,m,ok,skeleton())
        y=torch.where(m[:,None].repeat_interleave(6,-1).bool(),x,torch.randn_like(x))
        b,t=dynamics(y,m,ok,skeleton())
        torch.testing.assert_close(a*s[:,None],b*t[:,None])
        self.assertTrue(torch.equal(s,t))


class Surface(unittest.TestCase):
    def test_exact_projected_support(self):
        c=model()
        torch.manual_seed(133)
        m=expmap(torch.rand(2,13,2,3))
        n=torch.nn.functional.normalize(torch.randn(2,13,2,3),dim=-1)
        z,_=c.support(m,n)
        direct=(m@c.cloud*n[...,None]).sum(-2).amin(-1)
        torch.testing.assert_close(z[...,0],direct,atol=1.e-6,rtol=0.)

    def test_display_kinematics(self):
        c=model()
        torch.manual_seed(201)
        q=expmap(torch.randn(1,8,22,3)*.35)
        w,t=c.arms(q)
        j,r=forward_kinematics(q[0].numpy().astype(float),skeleton().numpy(),PARENTS,np.zeros((8,3)))
        ref=(j[:,20:22]-j[:,9:10])@r[:,9]
        np.testing.assert_allclose(w[0].numpy(),ref,atol=1.e-6)
        np.testing.assert_allclose(t[0].numpy(),r[:,9:10].transpose(0,1,3,2)@r[:,20:22],atol=1.e-6)

    def test_unchanged_rises_holds_padding(self):
        c=model()
        torch.manual_seed(239)
        x=example()
        x[...,3:135]=expmap(torch.randn(4,84,22,3)*1.3)[...,:2].flatten(-3)
        kind=torch.tensor([CHANGE,QUIET,GENERIC,EXPRESS])
        n=torch.full((4,),75)
        result=c.adjust(x,n,kind)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue(torch.equal(result[:3],x[:3]) and torch.equal(result[:,75:],x[:,75:]))
        self.assertTrue(torch.equal(result[...,:99],x[...,:99]))
        self.assertTrue((result[3]!=x[3]).any())
        y=x.clone()
        y[:,75:]=.72
        torch.testing.assert_close(c.adjust(y,n,kind)[:,:75],result[:,:75])
        torch.testing.assert_close(c.adjust(x[3:],n[3:],kind[3:]),result[3:],atol=8.e-6,rtol=1.e-5)

    def test_forearm_twist_preserves_surface(self):
        c=model()
        a=rot(example(1,75))
        b=a.clone()
        b[...,20:22,:,:]=expmap(torch.randn(1,75,2,3)*.13)
        y=c.share_twist(a,b)
        self.assertTrue((y[...,18:20,:,:]!=b[...,18:20,:,:]).any())
        for x,z in zip(c.arms(y),c.arms(b)):
            torch.testing.assert_close(x,z,atol=2.e-6,rtol=1.e-5)

    def test_crossing_and_parallel(self):
        a=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
        b=np.array([[[.25,.25,-1.],[.25,.25,1.],[.65,.25,.4]]])
        self.assertTrue(intersects(a,b))
        self.assertFalse(intersects(a,b+3.))
        self.assertFalse(intersects(a,a+.005))


class Selection(unittest.TestCase):
    def test_joint_gate(self):
        ref=dict(passed=486,short=23,side=181,seams=528,repeat=38,nod=40,shake=45)
        d=dict(study=dict(ref,short=30),display=dict(salute=40),
               cadence=dict(intervals_s=[0.,.52],excursion_cm=[0.,11.]),
               contact={"pair":dict(any_hit=1)})
        self.assertTrue(objective(d,ref)["eligible"])
        for k,v in (("seams",527),("short",22),("passed",480),("shake",32)):
            self.assertFalse(objective(dict(d,study=dict(d["study"],**{k:v})),ref)["eligible"])


class Audit(unittest.TestCase):
    def test_surface_interval_and_sweep_are_distinct(self):
        from round9.witness import summary
        v=summary({"x":dict(cross=[7],frames=[7,8],hit=[5,7],tested=80,crossing_other=[],
                            gap_cm=1.2),
                   "y":dict(cross=[],frames=[20],hit=[21],tested=90,crossing_other=[21],
                            gap_cm=None)})
        self.assertEqual([v[k] for k in ("cases","frames","any_hit","hit_frames","tested","paired","complete")],
                         [1,1,2,3,170,1,1])
        self.assertAlmostEqual(v["gap_cm"],1.2)

    def test_median_of_matched_requests(self):
        from round9.timing import paired
        ref=np.array([[200.,10.],[400.,20.],[100.,30.]])
        trial=ref+np.array([[1.,-2.],[3.,-2.],[14.,-2.]])
        t=paired(trial-ref)
        self.assertEqual(t["median"],[3.,-2.])
        self.assertEqual(t["ci"][1],[-2.,-2.])
        self.assertEqual(t,paired(trial-ref))

    def test_offline_plot_does_not_change_output_or_sample_again(self):
        from round9.attribution import paired
        from types import SimpleNamespace
        class Field(torch.nn.Module):
            def terminal(self,x):
                return self.fingers(x)
        class Offset(torch.nn.Module):
            def forward(self,x):
                z=x.clone()
                z[...,100]+=16.
                return z
        layer=Field()
        layer.fingers=Offset()
        net=SimpleNamespace(ad=layer,std=1.,mu=0.)
        used=[]
        def draw(batch,past,h,n):
            used.append(1)
            x=torch.zeros(2,180,201)
            out=(x+layer.terminal(x)/16.)[:,:n]
            return torch.cat([x[:,:h],out],dim=1)
        net.draw=draw
        a,b=paired(net,torch.nn.Identity(),[1,2],{},75)
        self.assertEqual(len(used),1)
        self.assertIsInstance(layer.fingers,Offset)
        self.assertTrue(np.all(a==0.))
        self.assertTrue(np.all(b[:,20:,100]==1.))
        self.assertTrue(np.all(b[:,:20]==0.))


    def test_four_source_omission_retains_pairs(self):
        from round9.tables import side_sensitivity
        rows=[dict(case_id=i,group=i//20,action="point_l") for i in range(80)]
        old={i:dict(continuous_success=i>=4) for i in range(80)}
        new={i:dict(continuous_success=i!=40) for i in range(80)}
        d=side_sensitivity(rows,old,new)
        self.assertEqual([d[k] for k in ("gain","loss","pp")],[4,1,3.75])
        self.assertAlmostEqual(d["low"],-100/60)
        self.assertAlmostEqual(d["high"],400/60)
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            side_sensitivity(rows[1:],old,new)

    def test_safe_standalone_payload(self):
        from round9.package import inline
        import json
        original={"q":"</script> & 手"}
        encoded=inline(original)
        self.assertNotIn("</script>",encoded)
        self.assertEqual(json.loads(encoded),original)
        with self.assertRaises(ValueError):
            inline({"bad":float("nan")})

    def test_missing_or_mutated_clip_rejected(self):
        from round9.package import verify
        from round9.measures import ROLES
        from round1.codec import sha256
        from tempfile import TemporaryDirectory
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            for item in ("frames","videos"):(path/item).mkdir()
            media=path/"videos/01_clap.mp4"
            frames=path/"frames/01_clap.bin"
            media.write_bytes(b"expected bytes")
            frames.write_bytes(bytes(342*6))
            v=dict(key="01_clap",file="videos/01_clap.mp4",frames=1,
                   reports=[{"role":k} for k in ROLES],projection=dict(sha256=sha256(frames)),
                   video=dict(nb_read_frames="1",sha256=sha256(media)))
            self.assertEqual(verify(path,v),frames)
            frames.write_bytes(bytes([2])*(342*6))
            with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                verify(path,v)
