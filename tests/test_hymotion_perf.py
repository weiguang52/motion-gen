import io,json,os,threading,types,unittest
import numpy as np
import torch
from serve.hymotion_fastfloor import floor_and_joints
from serve.hymotion_ipc import encode_packet,decode_packet,MAX_BYTES
from serve.hymotion_backend import HYMotionBackend


class PerfTests(unittest.TestCase):
    def test_floor_skinning_rotates_about_rest_joint(self):
        rest=torch.tensor([[.1,.2,.3]])
        vertices=torch.tensor([[1.,0.,0.],[-1.,.5,0.]])
        body=types.SimpleNamespace(j_template=rest,v_template=vertices,parents=torch.tensor([-1]),skin_weights=torch.tensor([[1.,0.,0.,0.]]).expand(2,-1),skin_indices=torch.zeros(2,4,dtype=torch.long))
        rot=torch.tensor([[[[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]]]])
        y,joints=floor_and_joints(rot,body,[-1])
        expected=(vertices-rest)@rot[0,0].T+rest
        torch.testing.assert_close(y[0],expected[:,1])
        torch.testing.assert_close(joints[0],rest)

    def test_binary_nested_roundtrip_retains_arrays_and_metadata(self):
        value=dict(motion=np.arange(60,dtype=np.float32).reshape(2,3,10),native=np.array([1,2],np.float64),meta={'text':'a person waves.','steps':16},robot={'root':np.zeros((10,3))})
        got=decode_packet(encode_packet(value))
        self.assertEqual(got['meta'],value['meta'])
        for key in ['motion','native']:np.testing.assert_array_equal(got[key],value[key]);self.assertEqual(got[key].dtype,value[key].dtype)
        with self.assertRaises(ValueError):encode_packet({'x':np.array([object()])})
        with self.assertRaises(ValueError):encode_packet({'x':float('nan')})
        with self.assertRaises(Exception):decode_packet(b'invalid zip')

    def backend(self,payload):
        read,write=os.pipe();backend=HYMotionBackend.__new__(HYMotionBackend)
        backend.process=types.SimpleNamespace(stdout=os.fdopen(read,'rb',buffering=0));backend._buffer=bytearray();backend._line_limit=65536
        def writer():
            with os.fdopen(write,'wb',buffering=0) as f:
                for start in range(0,len(payload),17):f.write(payload[start:start+17])
        worker=threading.Thread(target=writer);worker.start();return backend,worker

    def test_framing_handles_partial_reads_and_back_to_back_messages(self):
        data=encode_packet({'x':np.arange(200,dtype=np.float32)})
        payload=b'{"ready":true}\n'+json.dumps({'npz_bytes':len(data)}).encode()+b'\n'+data
        backend,worker=self.backend(payload)
        try:
            self.assertTrue(backend._read(2)['ready'])
            np.testing.assert_array_equal(backend._read(2)['x'],np.arange(200,dtype=np.float32))
        finally:worker.join();backend.process.stdout.close()

    def test_framing_rejects_invalid_size_and_truncated_body(self):
        for payload in [json.dumps({'npz_bytes':MAX_BYTES+1}).encode()+b'\n',b'{"npz_bytes":100}\nabc']:
            backend,worker=self.backend(payload)
            try:
                with self.assertRaises(RuntimeError):backend._read(2)
            finally:worker.join();backend.process.stdout.close()

if __name__=='__main__':unittest.main()

class RotaryCacheTests(unittest.TestCase):
    def test_moves_existing_values_without_recomputing_or_casting(self):
        from serve.hymotion_tuning import move_rotary_tables
        network=torch.nn.Module();network.layer=torch.nn.Linear(2,2)
        cos=torch.tensor([[.1,.2]],dtype=torch.float64);sin=cos+1
        network.layer.rotary_emb=types.SimpleNamespace(freqs_cis=(cos,sin))
        before=network.layer.weight.detach().clone()
        self.assertEqual(move_rotary_tables(network,torch.device('cpu')),1)
        a,b=network.layer.rotary_emb.freqs_cis
        torch.testing.assert_close(a,cos,rtol=0,atol=0);torch.testing.assert_close(b,sin,rtol=0,atol=0)
        self.assertEqual(a.dtype,torch.float64)
        torch.testing.assert_close(network.layer.weight,before,rtol=0,atol=0)

class IPCBoundsTests(unittest.TestCase):
    def test_rejects_forged_huge_shape_before_allocating(self):
        import zipfile
        member=io.BytesIO();np.lib.format.write_array_header_1_0(member,dict(descr='<f4',fortran_order=False,shape=(10**12,)))
        packet=io.BytesIO()
        with zipfile.ZipFile(packet,'w') as z:z.writestr('a0.npy',member.getvalue())
        with self.assertRaises(ValueError):decode_packet(packet.getvalue())
