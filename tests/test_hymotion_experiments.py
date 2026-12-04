import types,unittest
import numpy as np
import torch
from unittest.mock import patch
from serve.hymotion_experiments import Experiments,bucket_for,integrate_ab2
from serve.hymotion_gpu_post import smooth_translation,export_geometry
from serve.hymotion_export import rot6d_to_matrix,forward_kinematics,PARENTS

class Network(torch.nn.Module):
    def __init__(self):
        super().__init__();self.insert_start_token=True
        self.block=torch.nn.Identity();self.block.rotary_emb=types.SimpleNamespace(freqs_cis=torch.arange(500)[:,None].float())
class Probes(unittest.TestCase):
    def create(self,**env):
        with patch.dict('os.environ',env,clear=True):return Experiments(types.SimpleNamespace(motion_transformer=Network()))
    def test_buckets(self):
        self.assertEqual([bucket_for(x) for x in (20,60,64,65,120,180,240,360)],[64,64,64,128,128,256,256,360])
        for x in (0,361):
            with self.assertRaises(ValueError):bucket_for(x)
    def test_disabled_path_identical(self):
        e=self.create();e.prepare(60,16);x=torch.randn(2,360,4)
        y=e.forward(lambda **kw:kw['x']*2,x=x,x_mask_temporal=torch.ones(2,360,dtype=torch.bool))
        self.assertTrue(torch.equal(y,x*2));self.assertEqual(e.evaluated_branches,2)
    def test_trim_preserves_text_rope_and_noise(self):
        e=self.create(HYMOTION_TRIM='preserve');e.prepare(60,16)
        table=e.network.block.rotary_emb.freqs_cis[:,0]
        self.assertTrue(torch.equal(table[:65],torch.arange(65).float()));self.assertEqual(table[65],361)
        x=torch.randn(2,360,4);original=x.clone()
        y=e.forward(lambda **kw:kw['x']*2,x=x,x_mask_temporal=torch.ones(2,360,dtype=torch.bool))
        self.assertTrue(torch.equal(y[:,:64],x[:,:64]*2));self.assertTrue(torch.equal(x,original));self.assertEqual(y[:,64:].abs().sum(),0)
        e.prepare(360,16);self.assertEqual(e.network.block.rotary_emb.freqs_cis[65],65)
    def test_cfg_tail_really_uses_single_branch(self):
        e=self.create(HYMOTION_CFG_TAIL='3');e.prepare(60,16);batches=[]
        def f(**kw):batches.append(kw['x'].shape[0]);return kw['x']
        for _ in range(16):e.forward(f,x=torch.ones(2,360,4),timesteps=torch.zeros(2))
        self.assertEqual(batches,[2]*13+[1]*3);self.assertEqual(e.evaluated_branches,29)
    def test_ab2_call_budget_and_error_order(self):
        errors=[]
        for n in (10,20):
            calls=[]
            def fn(t,x):calls.append(float(t));return x
            y=integrate_ab2(fn,torch.ones(1),torch.linspace(0,1,n+1))[-1]
            self.assertEqual(len(calls),n);errors.append(abs(float(y)-np.e))
        self.assertGreater(errors[0]/errors[1],3)
        with self.assertRaises(ValueError):integrate_ab2(lambda t,x:x,torch.ones(1),torch.tensor([0.,.2,1.]))
    def test_savgol_edges(self):
        from scipy.signal import savgol_filter
        x=torch.randn(2,60,3)
        np.testing.assert_allclose(smooth_translation(x).numpy(),savgol_filter(x.numpy(),11,5,axis=1),atol=3e-7)
    def test_tensor_fk(self):
        rng=np.random.default_rng(7);six=rng.normal(size=(20,22,6)).astype('float32');trans=rng.normal(size=(20,3)).astype('float32');rest=rng.normal(size=(22,3)).astype('float32')
        local,xyz=export_geometry(six,trans,rest,PARENTS,'cpu')
        ref=rot6d_to_matrix(six);refxyz,_=forward_kinematics(ref,rest,PARENTS,trans)
        np.testing.assert_allclose(local,ref,atol=2e-7);np.testing.assert_allclose(xyz,refxyz,atol=3e-6)

class LaunchDefaults(unittest.TestCase):
    def test_production_cannot_inherit_unapproved_probes(self):
        from pathlib import Path
        text=(Path(__file__).resolve().parents[1]/'serve/start_hymotion_production.sh').read_text()
        for assignment in ('HYMOTION_TRIM=off','HYMOTION_PRECISION=strict','HYMOTION_SOLVER=euler','HYMOTION_CFG_TAIL=0'):
            self.assertIn('export '+assignment,text)
        self.assertIn('export HYMOTION_GPU_POST="${HYMOTION_GPU_POST:-1}"',text)
        self.assertIn('export HYMOTION_TORCH_COMPILE="${HYMOTION_TORCH_COMPILE:-1}"',text)

if __name__=='__main__':unittest.main()
