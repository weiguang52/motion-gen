import unittest
import torch
from serve.hymotion_batching import install_mesh_batching


class MeshBatchTests(unittest.TestCase):
    def test_frames_order_translation_and_global_floor_input_preserved(self):
        class Model:
            def __init__(self):self.sizes=[]
            def forward(self,p):
                self.sizes.append(len(p['rot6d']))
                x=p['rot6d']+p['trans'][:,None,:]
                return dict(vertices=x,vertices_wotrans=p['rot6d'],keypoints3d=x[:,:2])
        p=dict(rot6d=torch.arange(361*5*3,dtype=torch.float32).reshape(361,5,3),trans=torch.randn(361,3))
        old=Model().forward(p);model=Model();install_mesh_batching(model,120);new=model.forward(p)
        self.assertEqual(model.sizes,[120,120,120,1])
        for key in old:self.assertTrue(torch.equal(old[key],new[key]))
        self.assertEqual(old['vertices'][:,:,1].min(),new['vertices'][:,:,1].min())

    def test_short_sequences_remain_single_call(self):
        class Model:
            def forward(self,p):return p
        original=Model();model=Model();install_mesh_batching(model,120)
        p=dict(rot6d=torch.zeros(90,22,6))
        self.assertIs(model.forward(p),p)
        with self.assertRaises(ValueError):install_mesh_batching(original,-1)

if __name__=='__main__':unittest.main()
