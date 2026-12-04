import unittest
import numpy as np
from fastapi import HTTPException
from serve.tacd_export import export_tacd
from serve.hymotion_export import PARENTS,forward_kinematics
from serve.dart_backend import pack_chunks


class TACDTests(unittest.TestCase):
    def inputs(self):
        n=20;rest=np.zeros((22,3),np.float32);rest[0]=[.1,.2,.3]
        for j,p in enumerate(PARENTS):
            if p>=0:rest[j]=rest[p]+[.03,.1,.02]
        six=np.tile([1,0,0,1,0,0],(n,22,1));trans=np.arange(n*3).reshape(n,3)/100
        local=np.tile(np.eye(3),(n,22,1,1))
        xyz,_=forward_kinematics(local,rest-rest[0],PARENTS,trans)
        return xyz,six,trans,rest

    def test_direct_xyz_and_no_double_translation(self):
        xyz,six,trans,rest=self.inputs()
        c=export_tacd(xyz,six,trans,rest,PARENTS,'nod',{})
        result=pack_chunks([c]);np.testing.assert_array_equal(result['motion'][0],xyz.transpose(1,2,0))
        np.testing.assert_allclose(result['robot']['root_pos'][0],trans)
        self.assertEqual(result['backend'],'tacd_hymotion_lite')
        self.assertFalse(result['source_metadata']['mesh_decode'])
        self.assertEqual(result['head_rot_mats'].shape,(1,20,3,3))

    def test_rotation_side_mapping(self):
        xyz,six,trans,rest=self.inputs();six[:,21]=[0,-1,1,0,0,0]
        c=export_tacd(xyz,six,trans,rest,PARENTS,'right',{})
        np.testing.assert_allclose(c['right_wrist_rot_mats'][0],[[0,-1,0],[1,0,0],[0,0,1]])
        np.testing.assert_allclose(c['left_wrist_rot_mats'][0],np.eye(3))

    def test_invalid_native_outputs_fail(self):
        xyz,six,trans,rest=self.inputs()
        for bad in [xyz+1,np.full_like(xyz,np.nan),xyz[:-1]]:
            with self.assertRaises(ValueError):export_tacd(bad,six,trans,rest,PARENTS,'x',{})

    def test_request_validation(self):
        from serve.generate_server import GenerateRequest,_tacd_request
        d=_tacd_request(GenerateRequest(text='nod',num_frames=60))
        self.assertEqual(d['sampling_steps'],8);self.assertFalse(d['continue_from_previous'])
        for opts in [dict(sampling_steps=16),dict(continue_from_previous=True),dict(texts=['nod']),dict(num_frames=361)]:
            with self.assertRaises(HTTPException):_tacd_request(GenerateRequest(**dict(dict(text='nod'),**opts)))

if __name__=='__main__':unittest.main()
