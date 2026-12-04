"""Protocol tests; these synthetic arrays do not assess model quality."""
import unittest
import numpy as np
from serve.dart_backend import pack_chunks


def chunk(index, n, done=False):
    ident = np.tile(np.eye(3),(n,1,1)).tolist()
    return dict(backend='dart',variant='babel',segment_index=index,segment_frames=n,fps=30,done=done,text='wave',motion=np.zeros((22,3,n)).tolist(),local_rot_mats=np.tile(np.eye(3),(n,22,1,1)).tolist(),head_rot_mats=ident,left_wrist_rot_mats=ident,right_wrist_rot_mats=ident,global_orient=ident,transl=np.zeros((n,3)).tolist(),coordinate_system='Y-up',robot=dict(root_pos=np.zeros((n,3)).tolist(),root_rot_ang=[0]*n,root_yaw=[0]*n,next_root_rot_ang=0))


class DartExportTest(unittest.TestCase):
    def test_partial_last_primitive_and_rotations(self):
        r = pack_chunks([chunk(0,8),chunk(1,3,True)])
        self.assertEqual(r['motion'].shape,(1,22,3,11))
        self.assertEqual(r['right_wrist_rot_mats'].shape,(1,11,3,3))
        self.assertEqual(r['local_rot_mats'].shape,(1,11,22,3,3))
        self.assertEqual(r['fps'],30)
        self.assertEqual(r['lengths'].tolist(),[11])
        self.assertNotIn('hml_vec',r)

    def test_guard_meta_preserved(self):
        c=chunk(0,8,True);c['meta']={'final_seed':123,'retries_used':2,'fallback':True}
        result=pack_chunks([c])
        self.assertEqual(result['segment_meta'],[c['meta']])

    def test_truncated_stream_rejected(self):
        with self.assertRaises(ValueError): pack_chunks([chunk(0,8)])

    def test_fps_change_rejected(self):
        b=chunk(1,8,True);b['fps']=20
        with self.assertRaises(ValueError): pack_chunks([chunk(0,8),b])

    def test_missing_rotation_rejected(self):
        c=chunk(0,8,True);del c['head_rot_mats']
        with self.assertRaises((ValueError,KeyError)):pack_chunks([c])

    def test_nonfinite_rotation_rejected(self):
        c=chunk(0,8,True);c['head_rot_mats'][0][0][0]=float('nan')
        with self.assertRaises(ValueError):pack_chunks([c])

if __name__=='__main__':unittest.main()
