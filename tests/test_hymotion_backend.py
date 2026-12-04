import unittest
import numpy as np
from fastapi import HTTPException
from serve.hymotion_export import PARENTS,rot6d_to_matrix,forward_kinematics,export_chunk
from serve.dart_backend import pack_chunks


def rest_pose():
    rest=np.zeros((22,3),dtype=np.float32);rest[0]=[.1,.2,.3]
    for j,p in enumerate(PARENTS):
        if p>=0:rest[j]=rest[p]+np.array([.03,.1,.02])
    return rest


class HYExportTests(unittest.TestCase):
    def test_only_external_rig_buffers_may_be_missing(self):
        from serve.hymotion_export import validate_checkpoint_keys,EXTERNAL_RIG_BUFFERS
        validate_checkpoint_keys(list(EXTERNAL_RIG_BUFFERS),[])
        with self.assertRaises(RuntimeError):validate_checkpoint_keys(['motion_transformer.layers.0.weight'],[])
        with self.assertRaises(RuntimeError):validate_checkpoint_keys([],['unknown_weight'])

    def test_column_interleaved_rotation_convention(self):
        r=rot6d_to_matrix(np.array([0,-1,1,0,0,0]))
        np.testing.assert_allclose(r,[[0,-1,0],[1,0,0],[0,0,1]],atol=1e-7)
        with self.assertRaises(ValueError):rot6d_to_matrix(np.zeros(6))

    def test_translation_exactly_once(self):
        n=3;rot=np.tile(np.eye(3),(n,22,1,1));rest=rest_pose();trans=np.array([[0,0,0],[1,2,3],[3,2,1]],dtype=np.float32)
        xyz,_=forward_kinematics(rot,rest,PARENTS,trans)
        np.testing.assert_allclose(xyz,rest[None]+trans[:,None],atol=1e-6)

    def test_root_rotation_about_root_and_bone_lengths(self):
        n=2;rest=rest_pose();rotation=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        rot=np.tile(np.eye(3),(n,22,1,1));rot[:,0]=rotation
        xyz,_=forward_kinematics(rot,rest,PARENTS,np.zeros((n,3)))
        np.testing.assert_allclose(xyz[0],rest[0]+(rest-rest[0])@rotation.T,atol=1e-6)
        for j,p in enumerate(PARENTS):
            if p>=0:self.assertAlmostEqual(np.linalg.norm(xyz[0,j]-xyz[0,p]),np.linalg.norm(rest[j]-rest[p]),places=6)

    def test_protocol_backend_and_rotations_preserved(self):
        native=np.tile([1,0,0,1,0,0],(20,22,1));meta=dict(sampling_steps=8,disable_rewrite=True)
        chunk=export_chunk(native,np.zeros((20,3)),rest_pose(),PARENTS,'nod',meta)
        chunk['native_rot6d']=native.tolist()
        result=pack_chunks([chunk])
        self.assertEqual(result['backend'],'hymotion_lite')
        self.assertEqual(result['streaming_mode'],'whole_sequence')
        self.assertFalse(result['continuation_supported'])
        self.assertEqual(result['motion'].shape,(1,22,3,20))
        self.assertEqual(result['native_rot6d'].shape,(1,20,22,6))
        self.assertEqual(result['segment_meta'],[meta])
        np.testing.assert_allclose(result['head_rot_mats'],np.tile(np.eye(3),(1,20,1,1)))

    def test_bad_shapes_and_nan(self):
        native=np.tile([1,0,0,1,0,0],(20,22,1)).astype(float);native[0,0,0]=np.nan
        with self.assertRaises(ValueError):rot6d_to_matrix(native)
        with self.assertRaises(ValueError):forward_kinematics(np.tile(np.eye(3),(20,22,1,1)),rest_pose(),PARENTS,np.zeros((19,3)))


class HYRequestTests(unittest.TestCase):
    def test_stateless_default_and_explicit_frames(self):
        from serve.generate_server import GenerateRequest,_hymotion_request
        request=_hymotion_request(GenerateRequest(text='nod',num_frames=90,sampling_steps=16))
        self.assertEqual(request['num_frames'],90)
        self.assertFalse(request['continue_from_previous'])
        self.assertEqual(request['sampling_steps'],16)

    def test_unsupported_requests_fail(self):
        from serve.generate_server import GenerateRequest,_hymotion_request
        for fields in [dict(text='nod',continue_from_previous=True),dict(texts=['nod']),dict(text='nod',num_frames=19),dict(text='nod',num_frames=361),dict(text='nod',hand_guard=False),dict(text='nod',num_frames=90,motion_length=3)]:
            with self.assertRaises(HTTPException):_hymotion_request(GenerateRequest(**fields))

    def test_hy_step_option_not_silently_ignored(self):
        from serve.generate_server import GenerateRequest,_dart_request,_reject_dart_options
        request=GenerateRequest(text='nod',sampling_steps=8)
        with self.assertRaises(HTTPException):_dart_request(request)
        with self.assertRaises(HTTPException):_reject_dart_options(request)

if __name__=='__main__':unittest.main()
