import concurrent.futures
import unittest
from unittest.mock import patch
from fastapi import HTTPException
from serve.motion_cache import MotionResponseCache


class CacheTests(unittest.TestCase):
    def test_bypass_hit_and_all_generation_options(self):
        c=MotionResponseCache(); calls=[]
        def produce(req):
            calls.append(req.copy()); return str(len(calls)).encode()
        r=dict(text='a person waves.',num_frames=60,seed=10,sampling_steps=16,guidance_scale=5)
        a,status=c.sample('hy',r,produce,True)
        self.assertEqual(status,'MISS')
        self.assertEqual(c.sample('hy',r,produce,True),(a,'HIT'))
        self.assertEqual(c.sample('hy',r,produce,False)[1],'BYPASS')
        for k,v in dict(text='A person waves.',num_frames=120,seed=20,sampling_steps=8,guidance_scale=6).items():
            self.assertEqual(c.sample('hy',dict(r,**{k:v}),produce,True)[1],'MISS')
        self.assertEqual(c.sample('other-model',r,produce,True)[1],'MISS')

    def test_lru_capacity_bytes_and_failed_producer(self):
        c=MotionResponseCache(2,5)
        def run(i):return c.sample('hy',{'seed':i},lambda r:b'xx',True)
        run(1);run(2);run(1);run(3)
        self.assertEqual(run(2)[1],'MISS')
        self.assertLessEqual(c.size_bytes,5)
        self.assertEqual(c.sample('hy',{},lambda r:b'123456',True)[1],'SKIP_CAPACITY')
        def fail(r): raise RuntimeError('failed generation')
        with self.assertRaises(RuntimeError):c.sample('hy',{'fail':True},fail,True)
        self.assertEqual(c.sample('hy',{'fail':True},lambda r:b'ok',True)[1],'MISS')
        self.assertEqual(MotionResponseCache(0).sample('hy',{},lambda r:b'x',True)[1],'SKIP_CAPACITY')

    def test_concurrent_duplicate_only_generated_once(self):
        c=MotionResponseCache();calls=[]
        def produce(r):calls.append(1);return b'data'
        with concurrent.futures.ThreadPoolExecutor(8) as pool:
            results=list(pool.map(lambda _:c.sample('hy',{'seed':0},produce,True),range(20)))
        self.assertEqual(len(calls),1)
        self.assertEqual(sum(s=='HIT' for _,s in results),19)

    def test_route_with_fake_inference_and_no_startup(self):
        from serve.generate_server import app, generate, generate_stream, GenerateRequest
        class Fake:
            def sample(self,r):return b'fixed-npy-payload'
        with patch.object(app.state,'backend','hymotion_lite',create=True), patch.object(app.state,'hymotion',Fake(),create=True), patch.object(app.state,'motion_cache',MotionResponseCache(),create=True):
            body=dict(text='a person waves.',num_frames=60,use_cache=True)
            a=generate(GenerateRequest(**body));b=generate(GenerateRequest(**body))
            self.assertEqual(a.status_code,200)
            self.assertEqual(a.headers['x-motion-cache'],'MISS')
            self.assertEqual(b.headers['x-motion-cache'],'HIT')
            self.assertEqual(a.body,b.body)
            body['use_cache']=False
            self.assertEqual(generate(GenerateRequest(**body)).headers['x-motion-cache'],'BYPASS')
            with self.assertRaises(HTTPException):generate_stream(GenerateRequest(**body))
            body['continue_from_previous']=True
            with self.assertRaises(HTTPException):generate(GenerateRequest(**body))

    def test_stateful_backends_reject_explicit_cache(self):
        from serve.generate_server import GenerateRequest,_dart_request,_reject_dart_options
        req=GenerateRequest(text='nod',use_cache=True)
        for f in (_dart_request,_reject_dart_options):
            with self.assertRaises(HTTPException):f(req)

if __name__=='__main__':unittest.main()
